"""Glow: lines drawn in light. Vector displays in green, amber and white; an
oscilloscope; a trace drawn once and fading; neon signs on a dark brick wall with a
close-up of the glass; LED dot matrix and seven-segment displays; laser beams
through haze; and long-exposure light painting."""

import math

import numpy as np
from _common import dd, grid, inputs

TITLE = "glow: vector displays, oscilloscopes, neon, LEDs, lasers and light painting"

PX = 512
DOC = 1000.0

# ---------------------------------------------------------------------------
# Benchmark and sweep inputs (the standard 1000-unit document).


def _sphere(cx=500.0, cy=500.0, r=330.0, lat=9, lon=16, n=24, tilt=0.45, spin=0.3):
    """A wireframe globe: rings of latitude and meridians, rotated and projected."""
    lines = []
    ct, st, cs, ss = math.cos(tilt), math.sin(tilt), math.cos(spin), math.sin(spin)

    def proj(x, y, z):
        x, z = x * cs + z * ss, -x * ss + z * cs
        y, z = y * ct - z * st, y * st + z * ct
        k = 3.2 / (3.2 - z)
        return cx + r * x * k, cy + r * y * k

    for i in range(1, lat):
        phi = math.pi * i / lat - math.pi / 2
        t = np.linspace(0, 2 * math.pi, n * 2 + 1)
        lines.append(np.array([proj(math.cos(phi) * math.cos(a), math.sin(phi), math.cos(phi) * math.sin(a)) for a in t]))
    for j in range(lon):
        a = 2 * math.pi * j / lon
        t = np.linspace(-math.pi / 2, math.pi / 2, n + 1)
        lines.append(np.array([proj(math.cos(p) * math.cos(a), math.sin(p), math.cos(p) * math.sin(a)) for p in t]))
    return lines


_DOC = dd.Layer(DOC, DOC, density=1.024)
_GLOBE = _sphere()
_WORD = dd.text_field("LED", x=500, y=620, size=420, align="center", font="sans", weight=800, like=_DOC)

ARGS = {
    "beam": {"points": _GLOBE},
    "light_trail": {
        "points": np.stack([np.linspace(100, 900, 400), 500 + 250 * np.sin(np.linspace(0, 12, 400))], 1),
        "colors": ["#ff3355", "#ffcc22", "#22ff88", "#3388ff"],
        "sparks": 150,
    },
    "neon_tube": {"points": dd.vector_text("NEON", 500, 620, size=240, align="center"), "connect": True},
    "led_matrix": {"source": _WORD},
    "seven_segment": {"text": "12:45", "x": 60, "y": 330, "size": 300},
    "vector_text": {"text": "VECTOR TEXT", "x": 100, "y": 500, "size": 60},
}
TARGETS = {
    "beam": 150.0,
    "light_trail": 150.0,
    "neon_tube": 150.0,
    "led_matrix": 100.0,
    "seven_segment": 100.0,
    "laser_beams": 150.0,
    "tube_face": 30.0,
    "vector_text": 5.0,
}
SKIP_SWEEP = ["vector_text"]


def _night(px: int, doc: float) -> dd.Layer:
    """A near-black ground: light only shows against the dark."""
    return ground((0.012, 0.014, 0.016), px=px, w=doc, h=doc)


def _wall(px: int, doc: float) -> dd.Layer:
    return bricks(px=px, w=doc, h=doc)


def _screen(px: int, doc: float) -> dd.Layer:
    """A trace on a dark tube, for the glass to go over."""
    lay = _night(px, doc)
    s = np.linspace(0, 2 * np.pi, 900)
    lay.beam(np.stack([doc * (0.5 + 0.33 * np.sin(3 * s + np.pi / 2)), doc * (0.5 + 0.25 * np.sin(2 * s))], 1),
             color="#7dffb0", width=3)
    return lay


INPUTS = {
    "beam": _night,
    "light_trail": _night,
    "laser_beams": _night,
    "led_matrix": _night,
    "seven_segment": _night,
    "neon_tube": _wall,
    "tube_face": _screen,
}


@dd.program(size=(1000, 1000))
def scope(p, t: float = 0.0, ratio: float = 1.5):
    """An oscilloscope showing a Lissajous figure."""
    p.background(0)
    s = np.linspace(0, 2 * np.pi, 900)
    pts = np.stack([500 + 330 * np.sin(ratio * 2 * s + np.pi / 2 + t), 500 + 250 * np.sin(2 * s)], 1)
    p.beam(pts, color="#7dffb0", width=3, t=t)
    p.tube_face(graticule=10, bezel=40)


@dd.program(size=(1000, 1000))
def sign(p, word: str = "OPEN", color: str = "#ff3b22"):
    """A neon sign on a dark wall."""
    p.background(18, 10, 9)
    p.neon_tube(dd.vector_text(word, 500, 600, size=260, align="center"), color=color, connect=True, supports=200)


PROGRAMS = {"scope": scope, "sign": sign}

# ---------------------------------------------------------------------------
# Grounds


def ground(rgb=(0.0, 0.0, 0.0), px: int = PX, w: float = DOC, h: float = DOC) -> dd.Layer:
    """A flat, opaque ground of w x h document units, px pixels on its long edge."""
    d = px / max(w, h)
    a = np.ones((round(h * d), round(w * d), 4), np.float32)
    a[..., :3] = rgb
    return dd.Layer.from_numpy(a, density=d)


def bricks(px: int = PX, w: float = DOC, h: float = DOC, seed: int = 1, tone=(0.13, 0.055, 0.04)) -> dd.Layer:
    """A dark brick wall in running bond: bricks that vary in tone, rough faces and
    recessed mortar joints, as seen at night."""
    d = px / max(w, h)
    lay = dd.Layer(w, h, density=d)
    H, W = round(h * d), round(w * d)
    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / d
    bh, bw, m = 34.0, 100.0, 5.0
    row = np.floor(yy / bh)
    xo = xx + (row % 2) * bw / 2
    col = np.floor(xo / bw)
    fy, fx = yy - row * bh, xo - col * bw
    edge = np.minimum(np.minimum(fy, bh - fy), np.minimum(fx, bw - fx))
    face = np.clip((edge - m / 2) * d / 1.2 + 0.5, 0, 1)
    rng = np.random.default_rng(seed)
    var = rng.uniform(0.65, 1.3, (int(row.max()) + 2, int(col.max()) + 3))
    v = var[row.astype(int), col.astype(int)]
    n = dd.noise(scale=5, octaves=4, seed=seed, like=lay).numpy()
    n2 = dd.noise(scale=45, octaves=3, seed=seed + 1, like=lay).numpy()
    tex = 0.7 + 0.6 * n * (0.8 + 0.4 * n2)
    out = np.ones((H, W, 4), np.float32)
    mortar = (0.045, 0.043, 0.04)
    for k in range(3):
        out[..., k] = tone[k] * v * tex * face + mortar[k] * (0.7 + 0.5 * n) * (1 - face)
    return dd.Layer.from_numpy(out, density=d)


# ---------------------------------------------------------------------------
# Drawings (document units, 1000 x 1000 unless noted)


def terrain(cx=500.0, horizon=520.0, rows=14, cols=26, seed=2):
    """A wireframe landscape in perspective: ridges that rise toward the horizon."""
    rng = np.random.default_rng(seed)
    hgt = rng.uniform(0, 1, (rows + 1, cols + 1))
    for _ in range(2):
        hgt = (hgt + np.roll(hgt, 1, 0) + np.roll(hgt, 1, 1)) / 3
    lines = []
    pts = np.zeros((rows + 1, cols + 1, 2))
    for i in range(rows + 1):
        z = 1.0 + i * 0.55
        for j in range(cols + 1):
            x = (j / cols - 0.5) * 9.0
            side = min(1.0, abs(x) / 2.2) ** 1.5
            y = 1.6 - hgt[i, j] * 2.4 * side
            pts[i, j] = (cx + x / z * 260, horizon + y / z * 230)
    for i in range(rows + 1):
        lines.append(pts[i])
    for j in range(cols + 1):
        lines.append(pts[:, j])
    return lines


def cube(cx, cy, s, a, b=0.5):
    """The twelve edges of a cube, turned by a and tipped by b, in perspective."""
    v = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    v = v @ np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]]).T
    v = v @ np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]]).T
    k = 4.0 / (4.0 - v[:, 2:3])
    q = v[:, :2] * k * s + [cx, cy]
    return [np.array([q[i], q[j]]) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


def star(cx, cy, r0, r1, n=5, rot=-math.pi / 2):
    """A closed star polygon."""
    a = rot + np.arange(2 * n + 1) * math.pi / n
    r = np.where(np.arange(2 * n + 1) % 2 == 0, r0, r1)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def heart(cx, cy, s):
    t = np.linspace(0, 2 * np.pi, 220)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    return np.stack([cx + x * s, cy - y * s], 1)


def arrow(x0, y0, x1, y):
    """A neon arrow: a shaft and a head, drawn as one bent tube."""
    return np.array([[x0, y], [x1, y], [x1 - 60, y - 50], [x1, y], [x1 - 60, y + 50]], float)


def rose(cx, cy, r, k=5, n=1600):
    """A k-petal rose, traced once (for the decay sequence)."""
    t = np.linspace(0, np.pi, n)
    rr = r * np.cos(k * t)
    return np.stack([cx + rr * np.cos(t), cy + rr * np.sin(t)], 1)


# ---------------------------------------------------------------------------
# Cells


def vector_green():
    lay = ground()
    lay.beam(terrain(), color="#46ff7e", width=2.2, intensity=0.8)
    lay.beam(dd.vector_text("SECTOR 7", 500, 210, size=80, align="center"), color="#46ff7e", width=3, intensity=1.3)
    lay.beam(star(500, 360, 34, 14), color="#46ff7e", width=3)
    lay.tube_face(phosphor="#08140c", reflection=0.35)
    return lay


def vector_amber():
    lay = ground()
    lay.beam(cube(700, 600, 150, 0.6, 0.45), color="#ffb000", afterglow="#ff7a00", width=3)
    lay.beam(
        dd.vector_text("AMBER\nSYSTEM\nREADY", 90, 330, size=72, spacing=0.3), color="#ffb000", afterglow="#ff7a00",
        width=3.2, intensity=1.2,
    )
    lay.beam(np.array([[90, 800], [520, 800]], float), color="#ffb000", width=3)
    lay.tube_face(phosphor="#160c03", raster="scanlines", pitch=5, raster_strength=0.35)
    return lay


def vector_white():
    lay = ground()
    lay.beam(_sphere(500, 470, 290, spin=0.6), color="#dfe9ff", width=2.2, intensity=0.9, pacing="per_segment")
    lay.beam(dd.vector_text("WHITE P4", 500, 880, size=64, align="center"), color="#e8efff", width=3)
    lay.tube_face(phosphor="#0e1014", reflection=0.4)
    return lay


def vector_jitter():
    lay = ground()
    lines = dd.vector_text("UNSTEADY\nDEFLECTION", 500, 400, size=90, align="center")
    lay.beam(lines, color="#46ff7e", width=3, jitter=2.5, flicker=0.8, t=0.43, intensity=1.2)
    lay.beam(cube(500, 760, 110, 1.0), color="#46ff7e", width=3, jitter=1.5, flicker=0.5, t=0.43, focus=0.4)
    lay.tube_face(phosphor="#08140c", curvature=0.8)
    return lay


def scope_lissajous():
    lay = ground()
    s = np.linspace(0, 2 * np.pi, 1200)
    lay.beam(np.stack([500 + 330 * np.sin(3 * s + np.pi / 2), 500 + 250 * np.sin(2 * s)], 1), color="#7dffb0", width=3)
    lay.tube_face(graticule=10, bezel=40, phosphor="#0a1410")
    return lay


def scope_dual():
    lay = ground()
    x = np.linspace(120, 880, 600)
    sine = 330 + 110 * np.sin((x - 120) / 760 * 4 * 2 * np.pi)
    lay.beam(np.stack([x, sine], 1), color="#ffe14a", width=3)
    # A square wave: fast edges are faint, the slow flat tops bright.
    xs, ys = [], []
    per = 760 / 5
    for k in range(5):
        a = 120 + k * per
        xs += [a, a + per / 2, a + per / 2, a + per]
        ys += [600, 600, 760, 760]
    lay.beam(np.stack([xs, ys], 1), color="#4ee6ff", width=3)
    lay.tube_face(graticule=10, bezel=40, phosphor="#0a1214")
    return lay


def decay(t):
    """A rose traced once in a second on a long-persistence tube, at time t."""
    lay = ground()
    lay.beam(
        rose(500, 500, 380), color="#a9d8ff", afterglow="#b8ff4a", width=3, period=1.0, persistence=0.35,
        repeat=False, t=t, intensity=1.3,
    )
    lay.tube_face(phosphor="#0a120a", reflection=0.2)
    return lay


def neon_open():
    lay = bricks(seed=1)
    lay.neon_tube(dd.vector_text("OPEN", 500, 420, size=210, align="center", spacing=0.3), color="#ff3b22", width=15,
                  connect=True, supports=170)
    lay.neon_tube(heart(500, 700, 9.5), color="#ff2f9a", width=13)
    return lay


def neon_bar():
    lay = bricks(seed=3)
    lay.neon_tube(dd.vector_text("BAR", 500, 380, size=230, align="center", slant=0.15), color="#2f6bff", width=15,
                  connect=True)
    lay.neon_tube(dd.vector_text("COCKTAILS", 500, 610, size=80, align="center"), color="#ffd23a", width=9,
                  connect=True, brightness=1.2)
    lay.neon_tube(arrow(250, 0, 750, 800), color="#38ff8a", width=12)
    return lay


def neon_off():
    """The same tubes switched on and off, in room light."""
    lay = bricks(seed=5, tone=(0.32, 0.15, 0.11))
    lay.neon_tube(dd.vector_text("EAT", 500, 360, size=200, align="center"), color="#ff3b22", width=15,
                  brightness=0, connect=True, supports=150, shadow=0.8)
    lay.neon_tube(dd.vector_text("EAT", 500, 790, size=200, align="center"), color="#ff3b22", width=15,
                  connect=True, supports=150, flicker=0.9, t=0.2, seed=2)
    return lay


def neon_closeup():
    """A close look at the glass: the hot core, the highlight, a clip, an electrode
    boot and a painted-out crossover."""
    lay = bricks(seed=2, w=300, h=300, px=PX)
    a = np.array([[30, 110], [150, 110], [190, 70], [270, 70]], float)
    # The lower tube is painted out (brightness 0) along its right end.
    b = np.array([[40, 250, 1], [190, 250, 1], [200, 250, 0], [270, 250, 0]], float)
    lay.neon_tube([a, b], color="#ff4f1f", width=26, connect=True, supports=110)
    return lay


def led_text():
    lay = ground((0.02, 0.02, 0.02))
    f = dd.text_field("NEXT\n4 MIN", x=500, y=430, size=230, align="center", font="sans", weight=800, like=lay)
    lay.led_matrix(f, pitch=14, color="#ffae1a", levels=2)
    return lay


def led_color():
    lay = ground()
    img = inputs.photo(px=256)
    lay.led_matrix(img, pitch=18, size=0.8, brightness=1.4)
    return lay


def seg_clock():
    lay = ground((0.02, 0.015, 0.015))
    lay.seven_segment("12:45", x=95, y=330, size=260, color="#ff2d1a")
    lay.seven_segment("88.8", x=320, y=720, size=120, color="#ff2d1a", unlit=0.12)
    return lay


def seg_meter():
    lay = ground((0.01, 0.02, 0.025))
    lay.seven_segment("-3.14", x=110, y=240, size=200, color="#33e0ff", slant=0.08)
    lay.seven_segment("A1 F0", x=110, y=600, size=150, color="#56ff6a", slant=0.0, thickness=0.18)
    return lay


def lasers_fan():
    lay = ground((0.008, 0.008, 0.012))
    lay.laser_beams(count=11, spread=1.5, sheet=0.5, color="#28ff4a", t=1.0)
    return lay


def lasers_aimed():
    lay = ground((0.008, 0.008, 0.012))
    lay.laser_beams(x=60, y=520, targets=[(900, 180), (930, 470), (880, 820)], color="#ff2a6a", haze=0.9, t=2.0)
    lay.laser_beams(x=930, y=1000, count=6, angle=-2.05, spread=0.55, color="#3a6bff", haze=0.9, t=2.0)
    lay.laser_beams(x=120, y=1000, count=4, angle=-1.15, spread=0.3, color="#ffd23a", haze=0.9, t=2.0, width=2)
    return lay


def paint_wand():
    lay = ground((0.012, 0.012, 0.018))
    t = np.linspace(0, 1, 900)
    # A loop-de-loop swung by hand: slow at the ends, fast in the middle.
    s = 0.5 - 0.5 * np.cos(np.pi * t)
    x = 110 + 780 * s + 90 * np.sin(s * 6 * np.pi)
    y = 520 + 160 * np.sin(s * 2 * np.pi) - 90 * np.cos(s * 6 * np.pi)
    lay.light_trail(np.stack([x, y], 1), colors=["#ff3355", "#ffcc22", "#22ff88", "#3388ff", "#cc44ff"],
                    cycle=900, width=11, wobble=3)
    xs = np.linspace(150, 850, 300)
    lay.light_trail(np.stack([xs, 830 + 25 * np.sin(xs / 40)], 1), colors="#ffffff", width=6, strobe=40, duty=0.55)
    return lay


def paint_steel_wool():
    lay = ground((0.01, 0.01, 0.014))
    th = np.linspace(0, 2 * np.pi * 3, 600)
    rr = 230 + 6 * np.sin(th * 7)
    lay.light_trail(np.stack([500 + rr * np.cos(th), 430 + rr * 0.35 * np.sin(th)], 1), colors="#ff9a3a", width=5,
                    sparks=900, seed=3, intensity=0.8)
    return lay


def raster_tube():
    """Color vector art on a shadow-mask tube."""
    lay = ground()
    lay.beam(star(330, 420, 200, 80), color="#ff4a3a", width=5)
    lay.beam(cube(650, 420, 150, 0.4), color="#3aa0ff", width=5)
    lay.beam(dd.vector_text("RGB", 500, 830, size=150, align="center"), color="#5aff6a", width=6)
    lay.tube_face(raster="shadow_mask", pitch=9, raster_strength=0.8, phosphor="#101010", curvature=0.9)
    return lay


def paint_word():
    """A word written in the air with a penlight."""
    lay = ground((0.01, 0.01, 0.016))
    lines = dd.vector_text("hello", 470, 580, size=150, align="center", slant=0.25)
    lay.light_trail(lines, colors=["#7af0ff", "#c07aff"], cycle=500, width=9, wobble=5, seed=4)
    return lay


def sheet():
    rows = [
        ("vector displays", [
            (vector_green(), "beam: green phosphor, wireframe terrain"),
            (vector_amber(), "amber with afterglow, scanlines"),
            (vector_white(), "white, per-segment pacing"),
            (vector_jitter(), "jitter, flicker and soft focus"),
        ]),
        ("oscilloscope", [
            (scope_lissajous(), "Lissajous 3:2 on a graticule"),
            (scope_dual(), "two channels: fast edges are faint"),
            (decay(0.35), "drawn once: t = 0.35 s"),
            (decay(0.75), "t = 0.75 s"),
        ]),
        ("persistence, raster", [
            (decay(1.05), "t = 1.05 s: done, fading"),
            (decay(1.6), "t = 1.6 s"),
            (raster_tube(), "shadow-mask tube"),
            (paint_word(), "light painting: a penlight word"),
        ]),
        ("neon", [
            (neon_open(), "neon on a dark brick wall"),
            (neon_bar(), "blue, yellow and green tubes"),
            (neon_off(), "off in room light; flickering"),
            (neon_closeup(), "close-up: core, clip, boot, crossover"),
        ]),
        ("LEDs", [
            (led_text(), "LED dot matrix"),
            (led_color(), "full-color LED panel"),
            (seg_clock(), "seven-segment clock"),
            (seg_meter(), "seven-segment meter"),
        ]),
        ("lasers, light painting", [
            (lasers_fan(), "laser fan with sheets in haze"),
            (lasers_aimed(), "aimed beams land on targets"),
            (paint_wand(), "color wand and a strobe"),
            (paint_steel_wool(), "spinning steel wool"),
        ]),
    ]
    cells, labels = [], []
    for _, items in rows:
        for cell, label in items:
            cells.append(cell)
            labels.append(label)
    return grid(cells, labels, cols=4, cell=PX, title=TITLE, row_labels=[r[0] for r in rows], backdrop="black")
