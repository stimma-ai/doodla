"""Video frame-by-frame benchmarks: five representative animated overlays at
1280x720 and 1920x1080, measuring cold first-frame time and steady-state
per-frame time over consecutive frames at 30 fps.

Run via ``doodla bench video`` (or ``./dev bench video``).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

import doodla as dd

#: (width, height) pairs tested; 1080p first so ``sizes[0]`` checks the 1080p targets.
VIDEO_SIZES: tuple[tuple[int, int], ...] = ((1920, 1080), (1280, 720))
DEFAULT_FRAMES = 30
FPS = 30.0

#: Single-core steady-state per-frame targets (ms) at 1920x1080.
TARGETS: dict[str, float] = {
    "styled_text": 4.0,
    "word_stagger": 8.0,
    "lower_third": 8.0,
    "arrows": 4.0,
    "neon_title": 12.0,
}


def _ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    u = 1.0 - x
    return 1.0 - u * u * u


def _draw_arrowhead(p, tip_x: float, tip_y: float, angle: float, size: float, color: Any) -> None:
    """Draws a filled triangular arrowhead centered at ``(tip_x, tip_y)`` pointing along ``angle``."""
    ca, sa = math.cos(angle), math.sin(angle)
    bx, by = tip_x - ca * size, tip_y - sa * size
    nx, ny = -sa * size * 0.48, ca * size * 0.48
    p.push()
    p.no_stroke()
    p.fill(color)
    p.triangle(tip_x, tip_y, bx + nx, by + ny, bx - nx, by - ny)
    p.pop()


# ---------------------------------------------------------------------------
# Five benchmark programs (all 1920x1080 document units, transparent canvas)


@dd.program(size=(1920, 1080))
def styled_text(p, t: float = 0.0):
    """(a) One line of styled text (stroke + drop shadow) on a transparent canvas."""
    e = _ease_out(t / 0.45)
    alpha = max(12.0, 255.0 * e)
    dy = (1.0 - e) * 28.0 + math.sin(t * 2.5) * 3.0
    p.text_font("Inter")
    p.text_weight(700)
    p.text_size(84)
    p.text_align("center", "center")
    p.fill(255, 255, 255, alpha)
    p.stroke(16, 20, 32, alpha)
    p.stroke_weight(5)
    p.text("BREAKING THE SOUND BARRIER", p.width / 2, p.height / 2 + dy, stroke_behind=True)
    p.drop_shadow(shadow_offset=(4, 6), blur=8, color="#000000", opacity=0.65)


@dd.program(size=(1920, 1080))
def word_stagger(p, t: float = 0.0):
    """(b) Two-line title with per-word staggered opacity and vertical offset."""
    lines = [
        (["DESIGN", "IN", "MOTION"], 92.0, 700.0, 485.0),
        (["EVERY", "SINGLE", "FRAME"], 58.0, 500.0, 595.0),
    ]
    p.text_font("Inter")
    p.text_align("left", "center")
    p.no_stroke()
    word_idx = 0
    for words, size, weight, base_y in lines:
        p.text_size(size)
        p.text_weight(weight)
        space = size * 0.28
        widths = [p.text_width(w) for w in words]
        total_w = sum(widths) + space * max(0, len(words) - 1)
        x = (p.width - total_w) * 0.5
        for w, ww in zip(words, widths):
            local = (t - word_idx * 0.08) / 0.35
            e = _ease_out(local)
            alpha = 255.0 * e
            if alpha >= 1.0:
                dy = (1.0 - e) * 34.0
                p.fill(255, 255, 255, alpha)
                p.text(w, x, base_y + dy)
            x += ww + space
            word_idx += 1


@dd.program(size=(1920, 1080))
def lower_third(p, t: float = 0.0):
    """(c) Lower third: rounded bar, animated accent line, and two lines of text."""
    bar_e = _ease_out(t / 0.35)
    line_e = _ease_out((t - 0.05) / 0.40)
    txt1_e = _ease_out((t - 0.12) / 0.35)
    txt2_e = _ease_out((t - 0.22) / 0.35)

    bx, by, bw, bh = 110.0, 820.0, 680.0, 148.0
    slide_x = (1.0 - bar_e) * -60.0

    # Rounded dark bar
    p.no_stroke()
    p.fill(18, 22, 34, 226.0 * max(0.05, bar_e))
    p.rect(bx + slide_x, by, bw * max(0.05, bar_e), bh, 14.0)

    # Vertical accent line drawn on over time
    if line_e > 0.01:
        ax = bx + slide_x + 24.0
        ay0 = by + 22.0
        ay1 = ay0 + (bh - 44.0) * line_e
        p.stroke("#38bdf8")
        p.stroke_weight(6.0)
        p.stroke_cap("round")
        p.line(ax, ay0, ax, ay1)

    # Two text lines
    p.no_stroke()
    p.text_font("Inter")
    p.text_align("left", "baseline")
    if txt1_e > 0.01:
        p.text_weight(700)
        p.text_size(42)
        p.fill(255, 255, 255, 255.0 * txt1_e)
        p.text("ALEX RIVERA", bx + slide_x + 48.0, by + 68.0 + (1.0 - txt1_e) * 14.0)
    if txt2_e > 0.01:
        p.text_weight(400)
        p.text_size(26)
        p.fill(158, 178, 204, 255.0 * txt2_e)
        p.text("LEAD SOUND DESIGNER", bx + slide_x + 48.0, by + 112.0 + (1.0 - txt2_e) * 14.0)


# Prebuilt curved path for the curved arrow so path construction stays clean.
_CURVED_ARROW = (
    dd.Path()
    .move_to(1060.0, 760.0)
    .curve_to(1220.0, 280.0, 1480.0, 760.0, 1680.0, 320.0)
)
_CURVED_LEN = _CURVED_ARROW.length()


@dd.program(size=(1920, 1080))
def arrows(p, t: float = 0.0):
    """(d) Straight arrow and curved arrow drawn progressively (partial stroke)."""
    prog = max(0.04, _ease_out(t / 0.80))

    # Straight arrow
    x0, y0, x1, y1 = 220.0, 740.0, 820.0, 340.0
    ex = x0 + (x1 - x0) * prog
    ey = y0 + (y1 - y0) * prog
    p.no_fill()
    p.stroke("#f59e0b")
    p.stroke_weight(8.0)
    p.stroke_cap("round")
    p.stroke_dash()
    p.line(x0, y0, ex, ey)
    _draw_arrowhead(p, ex, ey, math.atan2(y1 - y0, x1 - x0), 28.0, "#f59e0b")

    # Curved arrow drawn progressively via dash length
    drawn = _CURVED_LEN * prog
    p.no_fill()
    p.stroke("#38bdf8")
    p.stroke_weight(8.0)
    p.stroke_cap("round")
    p.stroke_dash(drawn, _CURVED_LEN + 40.0)
    p.draw_path(_CURVED_ARROW)
    p.stroke_dash()
    tx, ty = _CURVED_ARROW.point_at(drawn)
    ang = _CURVED_ARROW.angle_at(drawn)
    _draw_arrowhead(p, tx, ty, ang, 28.0, "#38bdf8")


@dd.program(size=(1920, 1080))
def neon_title(p, t: float = 0.0):
    """(e) Neon/glow title with animated brightness pulse."""
    ramp = max(0.15, _ease_out(t / 0.35))
    pulse = 0.85 + 0.25 * math.sin(t * 10.0)
    p.text_font("Inter")
    p.text_weight(700)
    p.text_size(112)
    p.text_align("center", "center")
    p.no_stroke()
    p.fill(255, 255, 255, 255)
    p.text("NEON NIGHTS", p.width / 2, p.height / 2)
    p.neon(color="#ff2fd0", width=4.0, glow=22.0, strength=ramp * pulse, tube=True)


PROGRAMS: dict[str, dd.Program] = {
    "styled_text": styled_text,
    "word_stagger": word_stagger,
    "lower_third": lower_third,
    "arrows": arrows,
    "neon_title": neon_title,
}


# ---------------------------------------------------------------------------
# Timing helpers


def _frame_to_rgba(img: dd.Image) -> bytes:
    """Converts a rendered Image to raw 8-bit premultiplied RGBA bytes."""
    if hasattr(img, "rgba_bytes"):
        return img.rgba_bytes(premultiplied=True)
    arr = img.numpy(premultiplied=True)
    np.multiply(arr, np.float32(255.0), out=arr)
    np.add(arr, np.float32(0.5), out=arr)
    np.clip(arr, np.float32(0.0), np.float32(255.0), out=arr)
    return arr.astype(np.uint8).tobytes()


def measure_cold_one(name: str, width: int, threads: int = 1) -> dict[str, float]:
    """Measures cold first-frame time in a fresh Python process (imports done before
    timing, first render of frame 0 timed)."""
    code = (
        "import json, time, doodla as dd\n"
        "from doodla._video_bench import PROGRAMS, _frame_to_rgba\n"
        f"prog = PROGRAMS[{name!r}]\n"
        "t0 = time.perf_counter()\n"
        f"img = dd.render(prog, width={width}, t=0.0, facts=False)\n"
        "t1 = time.perf_counter()\n"
        "raw = _frame_to_rgba(img)\n"
        "t2 = time.perf_counter()\n"
        "assert len(raw) == img.width * img.height * 4\n"
        "print(json.dumps({'render_ms': (t1 - t0) * 1000.0, 'rgba_ms': (t2 - t0) * 1000.0}))\n"
    )
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(threads)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return {"render_ms": round(data["render_ms"], 2), "rgba_ms": round(data["rgba_ms"], 2)}


def measure_steady(name: str, width: int, frames: int = DEFAULT_FRAMES, threads: int = 1) -> dict[str, float]:
    """Measures steady-state per-frame time over ``frames`` consecutive frames at
    ``t = 0..frames/30`` in a subprocess with ``RAYON_NUM_THREADS=threads``."""
    code = (
        "import json, time, doodla as dd\n"
        "from doodla._video_bench import PROGRAMS, FPS, _frame_to_rgba\n"
        f"prog = PROGRAMS[{name!r}]\n"
        f"times = [i / FPS for i in range({frames})]\n"
        "# Warm up\n"
        f"for wt in (0.0, 0.5, 1.0):\n"
        f"    _frame_to_rgba(dd.render(prog, width={width}, t=wt, facts=False))\n"
        "# Single-frame render() + rgba_bytes\n"
        "r_ms = []\n"
        "t_ms = []\n"
        "for t in times:\n"
        "    t0 = time.perf_counter()\n"
        f"    img = dd.render(prog, width={width}, t=t, facts=False)\n"
        "    t1 = time.perf_counter()\n"
        "    raw = _frame_to_rgba(img)\n"
        "    t2 = time.perf_counter()\n"
        "    r_ms.append((t1 - t0) * 1000.0)\n"
        "    t_ms.append((t2 - t0) * 1000.0)\n"
        "r_ms.sort()\n"
        "t_ms.sort()\n"
        "mid = len(r_ms) // 2\n"
        "out = {\n"
        "    'render_ms': r_ms[mid],\n"
        "    'rgba_ms': t_ms[mid],\n"
        "    'mean_ms': sum(t_ms) / len(t_ms),\n"
        "}\n"
        "if hasattr(dd, 'render_frames'):\n"
        f"    for _ in dd.render_frames(prog, [0.0, 0.5], width={width}, format='rgba_premul'):\n"
        "        pass\n"
        "    t0 = time.perf_counter()\n"
        "    n = 0\n"
        f"    for raw in dd.render_frames(prog, times, width={width}, format='rgba_premul'):\n"
        "        n += 1\n"
        "    t1 = time.perf_counter()\n"
        f"    assert n == {frames}\n"
        f"    out['batch_ms'] = (t1 - t0) * 1000.0 / {frames}\n"
        "print(json.dumps(out))\n"
    )
    env = dict(os.environ)
    env["RAYON_NUM_THREADS"] = str(threads)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return {k: round(v, 2) for k, v in data.items()}


def run_video(
    sizes: tuple[tuple[int, int], ...] = VIDEO_SIZES,
    ops: list[str] | None = None,
    frames: int = DEFAULT_FRAMES,
    threads: int | None = None,
) -> dict[str, Any]:
    """Runs the video benchmark suite and returns a structured result dict."""
    if threads is None:
        threads = int(os.environ.get("RAYON_NUM_THREADS") or "1")
    size_labels = [f"{w}x{h}" for w, h in sizes]
    unknown = [o for o in (ops or []) if o not in PROGRAMS]
    if unknown:
        raise ValueError(f"video has no benchmark named {', '.join(map(repr, unknown))}")
    result: dict[str, Any] = {
        "family": "video",
        "sizes": size_labels,
        "frames": frames,
        "fps": FPS,
        "threads": threads,
        "ops": {},
        "programs": {},
    }
    for name in PROGRAMS:
        if ops and name not in ops:
            continue
        entry: dict[str, Any] = {
            "kind": "video",
            "target_ms": TARGETS[name],
            "ms": {},
            "cold_ms": {},
            "render_ms": {},
            "cold_render_ms": {},
            "batch_ms": {},
        }
        for (w, h), label in zip(sizes, size_labels):
            cold = measure_cold_one(name, w, threads=threads)
            steady = measure_steady(name, w, frames=frames, threads=threads)
            # Headline steady time uses batch_ms when render_frames is available, else rgba_ms.
            headline = steady.get("batch_ms", steady["rgba_ms"])
            entry["ms"][label] = headline
            entry["cold_ms"][label] = cold["rgba_ms"]
            entry["render_ms"][label] = steady["render_ms"]
            entry["cold_render_ms"][label] = cold["render_ms"]
            if "batch_ms" in steady:
                entry["batch_ms"][label] = steady["batch_ms"]
        if not entry["batch_ms"]:
            del entry["batch_ms"]
        result["programs"][name] = entry
    return result


def table_video(result: dict[str, Any], previous: dict[str, Any] | None = None) -> str:
    """Formats the video benchmark results as a table showing cold and steady times."""
    sizes = [str(s) for s in result["sizes"]]
    head = ["program"]
    for s in sizes:
        head += [f"{s} cold", f"{s} steady"]
    head += ["target", ""]
    if previous:
        head.append(f"vs saved ({sizes[0]})")
    rows = [head]
    for name, e in result["programs"].items():
        first = e["ms"].get(sizes[0])
        status = "ok" if first is not None and first <= e["target_ms"] else "MISS"
        row = [name]
        for s in sizes:
            c = e.get("cold_ms", {}).get(s)
            st = e["ms"].get(s)
            row.append(f"{c:.2f}" if c is not None else "-")
            row.append(f"{st:.2f}" if st is not None else "-")
        row += [f"{e['target_ms']:.0f}", status]
        if previous:
            old = previous.get("programs", {}).get(name, {}).get("ms", {}).get(sizes[0])
            if old and first:
                row.append(f"{(first - old) / old * 100:+.0f}%")
            else:
                row.append("new")
        rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = []
    for i, r in enumerate(rows):
        cells = [c.ljust(w) if j == 0 else c.rjust(w) for j, (c, w) in enumerate(zip(r, widths))]
        lines.append("  ".join(cells).rstrip())
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
