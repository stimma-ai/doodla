"""Speech and thought bubbles.

A bubble is a body (the balloon that holds the words) joined to one or more tails
(what points at the speaker). Both are plain ``Path`` geometry, merged into one
outline so the stroke runs cleanly around the join, which is the part that is
clumsy to do by hand.

- ``dd.bubble_path(x, y, w, h, to=..., shape=..., tail=...)`` returns the outline
  as a ``Path`` (use it to clip, emboss, offset or draw with any material).
- ``p.bubble(x, y, w, h, to=..., text=...)`` draws it with the current fill and
  stroke (dashes and joins included) and sets the words inside, sized to fit.
  Leave out ``w`` and ``h`` to size the bubble to the text.

Bodies: ``rect``, ``rounded``, ``pill``, ``oval``, ``squircle``, ``wobble``
(hand drawn), ``cloud`` (thought), ``scallop`` (nervous, shaky), ``burst``
(shout) and ``jagged`` (radio, phone, robot).

Tails: ``speech`` (a gently curved wedge), ``straight``, ``chat`` (a short
swoosh, like messaging apps), ``thought`` (a trail of shrinking puffs),
``zigzag`` (an electric bolt) and ``none``. Each body has a matching default.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from .. import _native
from .vector import Color

Path = _native.Path

SHAPES = ("rect", "rounded", "pill", "oval", "squircle", "wobble", "cloud", "scallop", "burst", "jagged")
TAILS = ("speech", "straight", "chat", "thought", "zigzag", "none")

#: The tail each body gets when ``tail`` is not given.
_DEFAULT_TAIL = {"cloud": "thought", "burst": "straight", "jagged": "zigzag", "scallop": "speech"}

#: How much of the body's width and height is safe for words, and whether the
#: safe area is a box or an ellipse.
_SAFE = {
    "rect": (1.0, 1.0, "box"),
    "rounded": (0.96, 0.92, "box"),
    "pill": (0.86, 0.94, "box"),
    "squircle": (0.86, 0.86, "box"),
    "jagged": (0.88, 0.80, "box"),
    "oval": (1.0, 1.0, "ellipse"),
    "wobble": (0.92, 0.92, "ellipse"),
    "cloud": (0.74, 0.70, "ellipse"),
    "scallop": (0.86, 0.84, "ellipse"),
    "burst": (0.64, 0.62, "ellipse"),
}


def _check(name: str, value: str, allowed: tuple[str, ...]) -> str:
    v = str(value).lower()
    if v not in allowed:
        import difflib

        near = difflib.get_close_matches(v, allowed, n=1)
        hint = f" (did you mean {near[0]!r}?)" if near else ""
        raise ValueError(f"bubble {name} {value!r} is not one of {', '.join(allowed)}{hint}")
    return v


def _ellipse_points(x: float, y: float, rx: float, ry: float, n: int, phase: float = 0.0) -> np.ndarray:
    """``n`` points spread evenly by arc length around an ellipse."""
    fine = np.linspace(0, 2 * math.pi, 721)
    px, py = rx * np.cos(fine), ry * np.sin(fine)
    seg = np.hypot(np.diff(px), np.diff(py))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    want = (np.arange(n) + phase) / n * s[-1]
    a = np.interp(want, s, fine)
    return np.stack([x + rx * np.cos(a), y + ry * np.sin(a)], -1)


def _perimeter(rx: float, ry: float) -> float:
    h = ((rx - ry) / (rx + ry)) ** 2 if rx + ry > 0 else 0.0
    return math.pi * (rx + ry) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def _body(shape: str, x: float, y: float, w: float, h: float, *, radius: float | None, bumps: int | None,
          depth: float, jitter: float, seed: int) -> Path:
    rx, ry = w / 2, h / 2
    m = min(w, h)
    rng = random.Random(seed * 7919 + 17)
    if shape == "rect":
        return Path.rect(x - rx, y - ry, w, h)
    if shape == "rounded":
        r = 0.2 * m if radius is None else radius
        return Path.rect(x - rx, y - ry, w, h, min(r, m / 2))
    if shape == "pill":
        return Path.rect(x - rx, y - ry, w, h, m / 2)
    if shape == "oval":
        return Path.ellipse(x, y, rx, ry)
    if shape == "squircle":
        return Path.superellipse(x, y, rx, ry, n=4.0)
    if shape == "wobble":
        n = bumps or 9
        pts = _ellipse_points(x, y, rx, ry, n, phase=rng.random())
        out = []
        for px, py in pts:
            k = 1 + (rng.random() * 2 - 1) * 0.07 * (jitter / 0.25 if jitter else 1)
            out.append((x + (px - x) * k, y + (py - y) * k))
        return Path.spline(out, close=True)
    if shape == "cloud":
        # Puffs of mixed size on an inner ellipse, merged into one outline.
        rb = 0.2 * m
        ax, ay = max(rx - rb, rx * 0.35), max(ry - rb, ry * 0.35)
        n = bumps or max(6, round(_perimeter(ax, ay) / (1.45 * rb)))
        centers = _ellipse_points(x, y, ax, ay, n, phase=rng.random())
        out = Path.ellipse(x, y, ax * 1.02, ay * 1.02)
        for cx, cy in centers:
            r = rb * (1 + (rng.random() * 2 - 1) * jitter)
            out = out.union(Path.circle(float(cx), float(cy), r))
        return out
    if shape == "scallop":
        # Points on the ellipse joined by arcs that bow inward.
        n = bumps or max(10, round(_perimeter(rx, ry) / (0.22 * m)))
        pts = _ellipse_points(x, y, rx, ry, n, phase=rng.random())
        p = Path().move_to(*pts[0])
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            mx, my = (a + b) / 2
            k = 0.32 * (1 + (rng.random() * 2 - 1) * jitter)
            chord = math.hypot(*(b - a))
            dx, dy = x - mx, y - my
            d = math.hypot(dx, dy) or 1.0
            p.quad_to(mx + dx / d * chord * k, my + dy / d * chord * k, *b)
        return p.close()
    if shape == "burst":
        n = bumps or max(12, round(_perimeter(rx, ry) / (0.24 * m)))
        outer = _ellipse_points(x, y, rx, ry, n, phase=rng.random())
        pts = []
        for i in range(n):
            ox, oy = outer[i]
            nx, ny = outer[(i + 1) % n]
            k = 1 + (rng.random() * 2 - 1) * jitter * 0.6
            pts.append((x + (ox - x) * k, y + (oy - y) * k))
            ix, iy = (ox + nx) / 2, (oy + ny) / 2
            pts.append((x + (ix - x) * (1 - depth), y + (iy - y) * (1 - depth)))
        return Path.polyline(pts, close=True)
    if shape == "jagged":
        r = 0.12 * m if radius is None else radius
        base = Path.rect(x - rx, y - ry, w, h, min(r, m / 2))
        length = base.length()
        step = 0.07 * m
        n = max(16, 2 * round(length / step / 2))
        amp = 0.035 * m
        pts = []
        for i in range(n):
            s = i / n * length
            px, py = base.point_at(s)
            tx, ty = base.tangent_at(s)
            # The outward normal of a clockwise outline (y down) is (-ty, tx) or
            # (ty, -tx); pick the one that leaves the center.
            nx, ny = ty, -tx
            if (px - x) * nx + (py - y) * ny < 0:
                nx, ny = -nx, -ny
            o = amp * (1 if i % 2 else -1) * (1 + (rng.random() * 2 - 1) * jitter)
            pts.append((px + nx * o, py + ny * o))
        return Path.polyline(pts, close=True)
    raise AssertionError(shape)


def _bolt(body: Path, bx: float, by: float, tx: float, ty: float, px: float, py: float, tw: float, m: float,
          segs: int, scale: float, seed: int) -> Path:
    """A zigzag tail from ``(bx, by)`` to ``(tx, ty)``, kinked ``scale`` times the usual amount."""
    rng = random.Random(seed * 13 + 3)
    left, right = [], []
    for i in range(segs):
        t = i / segs
        amp = scale * (0.16 * m) * (1 if i % 2 else -1) * (0.8 + 0.4 * rng.random())
        cx = bx + (tx - bx) * t
        cy = by + (ty - by) * t
        hw = tw / 2 * (1 - t) ** 0.8
        kx, ky = cx + px * amp, cy + py * amp
        # Kink only where the whole width of the bolt is clear of the body.
        if i > 0 and not any(body.contains(kx + px * o, ky + py * o) for o in (-hw, 0.0, hw)) \
                and not body.contains(cx, cy):
            cx, cy = kx, ky
        left.append((cx + px * hw, cy + py * hw))
        right.append((cx - px * hw, cy - py * hw))
    return Path.polyline(left + [(tx, ty)] + right[::-1], close=True)


def _edge(body: Path, x: float, y: float, ux: float, uy: float, reach: float) -> float:
    """Distance from ``(x, y)`` along ``(ux, uy)`` to where it leaves the body."""
    lo, hi = 0.0, reach
    for _ in range(40):
        mid = (lo + hi) / 2
        if body.contains(x + ux * mid, y + uy * mid):
            lo = mid
        else:
            hi = mid
    return lo


def _tail(kind: str, body: Path, x: float, y: float, w: float, h: float, to: tuple[float, float], *,
          width: float | None, bend: float, puffs: int, gap: float, seed: int) -> tuple[Path | None, list[Path]]:
    """The tail toward ``to``: a part merged into the body, and separate pieces
    (thought puffs) that stay apart from it."""
    tx, ty = float(to[0]), float(to[1])
    dx, dy = tx - x, ty - y
    dist = math.hypot(dx, dy)
    if kind == "none" or dist == 0 or body.contains(tx, ty):
        return None, []
    ux, uy = dx / dist, dy / dist
    if gap:
        # Stop short of the speaker.
        dist = max(dist - gap, 0.0)
        tx, ty = x + ux * dist, y + uy * dist
        if body.contains(tx, ty):
            return None, []
    px, py = -uy, ux  # perpendicular, to the right of the direction of travel
    m = min(w, h)
    e = _edge(body, x, y, ux, uy, dist)
    ex, ey = x + ux * e, y + uy * e
    out_len = dist - e

    if kind == "thought":
        n = max(1, puffs)
        rng = random.Random(seed * 31 + 5)
        squash = [0.82 + 0.1 * rng.random() for _ in range(n)]
        ang = math.atan2(uy, ux) + math.pi / 2

        def puff(i: int, r: float, s: float) -> Path:
            # A slightly flattened puff, long across the trail.
            return Path.ellipse(0, 0, r, r * squash[i]).rotate(ang).translate(ex + ux * s, ey + uy * s)

        def fit(length: float) -> tuple[list[float], float]:
            # Shrink the puffs to a short trail; on a long one grow them a little
            # and spread them out so the last puff ends at the tip.
            r0, r1 = 0.1 * m, 0.035 * m
            radii = [r0 + (r1 - r0) * (i / max(1, n - 1)) for i in range(n)]
            gap = 0.06 * m
            k = max(length, 1e-6) / (sum(2 * r for r in radii) + gap * n)
            radii = [r * min(k, 1.3) for r in radii]
            return radii, (gap * k if k < 1 else (length - sum(2 * r for r in radii)) / n)

        radii, gap = fit(out_len)
        # The edge was found along the center line, but a puff is wider than that
        # line: slide the trail out until the first puff clears the body, then fit
        # the puffs again into what is left of the trail.
        clear = max(0.3 * gap, 0.01 * m)
        slide = 0.0
        for _ in range(80):
            # Checked on the refitted puff, so the one drawn is the one that clears.
            if body.intersect(puff(0, radii[0] + clear, slide + gap + radii[0])).area() <= 1e-6:
                break
            slide += 0.1 * radii[0]
            radii, gap = fit(max(out_len - slide, 1e-6))
        s = slide + gap
        pieces = []
        for i, r in enumerate(radii):
            s += r
            pieces.append(puff(i, r, s))
            s += r + gap
        return None, pieces

    tw = width if width is not None else {"chat": 0.3, "zigzag": 0.22}.get(kind, 0.2) * m
    tw = min(tw, 0.9 * m)
    # Root the tail inside the body so the union hides its base.
    inset = min(0.5 * tw + 0.1 * m, e * 0.8)
    bx, by = ex - ux * inset, ey - uy * inset
    for _ in range(12):
        if body.contains(bx + px * tw / 2, by + py * tw / 2) and body.contains(bx - px * tw / 2, by - py * tw / 2):
            break
        inset = min(inset + 0.05 * m, e * 0.95)
        bx, by = ex - ux * inset, ey - uy * inset
    l1 = (bx + px * tw / 2, by + py * tw / 2)
    r1 = (bx - px * tw / 2, by - py * tw / 2)
    length = math.hypot(tx - bx, ty - by)

    if kind == "zigzag":
        segs = max(3, min(7, round(length / (0.22 * m))))
        # Each retry kinks less, until the bolt leaves the body once (one outline).
        for scale in (1.0, 0.6, 0.35, 0.0):
            bolt = _bolt(body, bx, by, tx, ty, px, py, tw, m, segs, scale, seed)
            if len(body.union(bolt).subpaths()) == 1:
                break
        return bolt, []

    b = {"straight": 0.0, "chat": bend * 2.6}.get(kind, bend)
    off = b * length
    # A chat swoosh bows its outer side more than its inner side; which side is
    # outer follows the sign of the bend, so the two sides never cross.
    fl, fr = (1.0, 0.4 if kind == "chat" else 1.0) if b >= 0 else (0.4 if kind == "chat" else 1.0, 1.0)
    m1 = ((l1[0] + tx) / 2 + px * off * fl, (l1[1] + ty) / 2 + py * off * fl)
    m2 = ((r1[0] + tx) / 2 + px * off * fr, (r1[1] + ty) / 2 + py * off * fr)
    p = Path().move_to(*l1).quad_to(*m1, tx, ty).quad_to(*m2, *r1).close()
    return p, []


def _targets(to: Any) -> list[tuple[float, float]]:
    if to is None:
        return []
    arr = np.asarray(to, dtype=float)
    if arr.ndim == 1:
        if arr.shape != (2,):
            raise ValueError(f"bubble to= must be a point (x, y) or a list of points, got {to!r}")
        return [(float(arr[0]), float(arr[1]))]
    if arr.ndim == 2 and arr.shape[1] == 2:
        return [(float(a), float(b)) for a, b in arr]
    raise ValueError(f"bubble to= must be a point (x, y) or a list of points, got {to!r}")


class Bubble(dict):
    """What ``bubble_path(..., parts=True)`` and ``p.bubble()`` return: ``path`` (the
    whole outline), ``body`` (the balloon alone), ``tails`` (each tail's Path),
    ``x, y, w, h`` (the body box, centered at ``x, y``), ``text_box`` (the safe area
    for words, ``x, y, w, h`` from its top-left), and ``text_shape`` ('box' or
    'ellipse')."""

    __getattr__ = dict.__getitem__


def bubble_path(x: float, y: float, w: float, h: float | None = None, to: Any = None, *, shape: str = "oval",
                tail: str | None = None, tail_width: float | None = None, bend: float = 0.12, puffs: int = 3,
                gap: float = 0.0,
                radius: float | None = None, bumps: int | None = None, depth: float = 0.3,
                jitter: float = 0.25, seed: int | None = None, parts: bool = False):
    """The outline of a speech or thought bubble as one ``Path``.

    The body is centered at ``(x, y)``, ``w`` wide and ``h`` tall (``h`` defaults to
    ``w``). ``to`` is the point the tail aims at (the speaker's mouth), or a list
    of points for several tails; the tail starts at the body's edge and ends there.

    ``shape``: 'rect', 'rounded', 'pill', 'oval' (default), 'squircle', 'wobble'
    (hand drawn), 'cloud' (thought), 'scallop' (shaky), 'burst' (shout) or
    'jagged' (radio, phone, robot). ``tail``: 'speech', 'straight', 'chat',
    'thought', 'zigzag' or 'none'; by default it matches the shape (thought puffs
    for a cloud, a straight spike for a burst, a bolt for jagged, else speech).

    ``tail_width`` is the tail's width where it meets the body (default a fifth of
    the body's short side). ``gap`` stops the tip that far short of ``to``. ``bend`` curves the tail sideways (0 straight, negative
    the other way). ``puffs`` counts thought puffs. ``radius`` rounds 'rounded' and
    'jagged' corners. ``bumps`` sets how many puffs, points or wobbles go round the
    body; ``depth`` how deep a burst's spikes cut (0..1); ``jitter`` how irregular
    puffs and spikes are (0 even). ``seed`` picks the irregularity (default the
    program's seed, or 0 outside a program).

    ``parts=True`` returns a ``Bubble`` with the body, tails and text area too.
    """
    h = w if h is None else h
    w, h = float(w), float(h)
    if w <= 0 or h <= 0:
        raise ValueError(f"bubble size must be positive, got {w} x {h}")
    if seed is None:
        from .._ops import ENV

        seed = int(ENV.get().get("_seed", 0))
    shape = _check("shape", shape, SHAPES)
    kind = _check("tail", tail if tail is not None else _DEFAULT_TAIL.get(shape, "speech"), TAILS)
    body = _body(shape, x, y, w, h, radius=radius, bumps=bumps, depth=float(depth), jitter=float(jitter), seed=seed)
    whole = body.copy()
    tails: list[Path] = []
    extra: list[Path] = []
    for i, target in enumerate(_targets(to)):
        joined, pieces = _tail(kind, body, x, y, w, h, target, width=tail_width, bend=float(bend), puffs=int(puffs),
                               gap=float(gap), seed=seed + i)
        if joined is not None:
            whole = whole.union(joined)
            tails.append(joined)
        if pieces:
            t = Path()
            for piece in pieces:
                t.extend(piece)
            tails.append(t)
            extra.extend(pieces)
    for piece in extra:
        whole.extend(piece)
    if not parts:
        return whole
    sx, sy, kind_area = _SAFE[shape]
    if kind_area == "ellipse":
        # The largest box with the shape's proportions inside the safe ellipse.
        sx, sy = sx / math.sqrt(2), sy / math.sqrt(2)
    tw, th = w * sx, h * sy
    return Bubble(path=whole, body=body, tails=tails, x=x, y=y, w=w, h=h,
                  text_box=(x - tw / 2, y - th / 2, tw, th), text_shape=kind_area, shape=shape, tail=kind,
                  text_ellipse=(x, y, w * _SAFE[shape][0] / 2, h * _SAFE[shape][1] / 2))


def size_for_text(shape: str, text_w: float, text_h: float, padding: float) -> tuple[float, float]:
    """The body size whose safe text area holds a ``text_w x text_h`` block with
    ``padding`` around it."""
    shape = _check("shape", shape, SHAPES)
    sx, sy, kind_area = _SAFE[shape]
    bw, bh = text_w + 2 * padding, text_h + 2 * padding
    if kind_area == "ellipse":
        sx, sy = sx / math.sqrt(2), sy / math.sqrt(2)
    w, h = bw / sx, bh / sy
    if shape == "pill":
        # The round ends take half the height each.
        w = max(w, bw + h * 0.55)
    return w, h


def _bubble_method(self, x: float, y: float, w: float | None = None, h: float | None = None, to: Any = None, *,
                   text: str | None = None, shape: str = "oval", tail: str | None = None,
                   padding: float | None = None, max_width: float | None = None, text_fill: Any = None,
                   align: str = "center", shadow: Any = None, shadow_fill: Any = None, **options: Any) -> Bubble:
    """Draws a speech or thought bubble centered at ``(x, y)`` with the current fill
    and stroke, its tail aimed at ``to``, and returns its geometry (a ``Bubble``:
    ``path``, ``body``, ``tails``, ``x, y, w, h``, ``text_box``).

    ``text`` is set inside with the current text settings (font, size, weight,
    leading), centered, in ``text_fill`` (default: the stroke color, else black),
    shrunk if it would not fit. Leave out ``w`` and ``h`` to size the bubble to the
    text: it is sized for lines ``max_width`` wide (default 14 em; text flowing
    in a rounded body may use more of its middle) and ``padding`` (default
    0.6 em) keeps them off the edge. ``shadow=(dx, dy)`` draws a solid offset
    shadow behind it in ``shadow_fill`` (default black at 85%).

    ``shape``, ``tail`` and the other keywords are those of ``bubble_path``:
    shapes 'rect', 'rounded', 'pill', 'oval', 'squircle', 'wobble', 'cloud',
    'scallop', 'burst', 'jagged'; tails 'speech', 'straight', 'chat', 'thought',
    'zigzag', 'none'. ``stroke_dash`` before the call gives a whispered bubble.
    """
    size = float(self.text_size())
    pad = 0.6 * size if padding is None else float(padding)
    if w is None or h is None:
        if text is None:
            raise ValueError("bubble needs w and h, or text to size itself to")
        mw = 14 * size if max_width is None else float(max_width)
        if w is not None:
            mw = min(mw, float(w))
        tb = self.text_bounds(str(text), 0, 0, width=mw)
        tw, th = size_for_text(shape, tb["w"], tb["h"], pad)
        if w is None:
            w = tw
        if h is None:
            h = th
    b = bubble_path(x, y, w, h, to, shape=shape, tail=tail, parts=True, **options)
    paint = self._paint_state()
    sw = float(paint.get("stroke_weight") or 0.0) if paint.get("stroke") is not None else 0.0
    if shadow is not None and shadow is not False:
        dx, dy = (0.06 * min(b.w, b.h),) * 2 if shadow is True else (float(shadow[0]), float(shadow[1]))
        self.push()
        self.no_stroke()
        self.fill(shadow_fill if shadow_fill is not None else (0, 0, 0, 217))
        ghost = b.path.offset(sw / 2) if sw > 0 else b.path
        self.draw_path(ghost.translate(dx, dy))
        self.pop()
    self.draw_path(b.path)
    if text is not None:
        # A Color keeps its value whatever the color mode or its maxima.
        ink = text_fill if text_fill is not None else Color(*(paint.get("stroke") or (0, 0, 0, 255)))
        self.push()
        self.no_stroke()
        self.fill(ink)
        if b.text_shape == "ellipse":
            # Lines flow inside the safe ellipse, long in the middle and short at
            # the top and bottom, as balloons are lettered.
            cx, cy, ex, ey = b.text_ellipse
            inset = min(0.7 * pad, 0.25 * min(ex, ey))
            pts = _ellipse_points(cx, cy, max(1.0, ex - inset), max(1.0, ey - inset), 72).tolist()
            self.text(str(text), cx, cy, inside=pts, align=align, valign="center", fit="shrink")
        else:
            bx, by, bw, bh = b.text_box
            inset = min(pad, 0.2 * min(bw, bh))
            self.text(str(text), bx + inset, by + inset, max(1.0, bw - 2 * inset), max(1.0, bh - 2 * inset),
                      align=align, valign="center", fit="shrink")
        self.pop()
    return b


def _install(ns: dict) -> list[str]:
    from ..canvas import Canvas

    Canvas.bubble = _bubble_method
    _bubble_method.__name__ = "bubble"
    _bubble_method.__qualname__ = "Canvas.bubble"
    ns["bubble_path"] = bubble_path
    ns["bubblePath"] = bubble_path
    ns["Bubble"] = Bubble
    return ["bubble_path", "Bubble"]
