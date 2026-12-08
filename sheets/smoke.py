"""Showcase sheet for the smoke family: smoke, steam, fog, mist, clouds and dust in
light, as transparent layers over small scenes.

Rows: each character; one plume at six times; colored and backlit smoke; smoke
around obstacles; fog with light shafts; smoke shaped by text, rings and paths;
vortex rings, temperature and clean alpha compositing.
"""

from __future__ import annotations

import numpy as np
from _common import dd, grid

TITLE = "smoke: smoke, steam, fog, clouds and light"

CELL = 420
DOC = 1000.0


def _d(px: int = CELL) -> float:
    return px / DOC


# ---------------------------------------------------------------------------
# Small scenes


def canvas(top: str, bottom: str | None = None, px: int = CELL):
    """A square canvas with a vertical background gradient."""
    c = dd.Canvas(DOC, DOC, density=_d(px))
    c.background(top)
    if bottom:
        c.no_stroke()
        c.fill(c.linear_gradient(0, 0, 0, DOC, [top, bottom]))
        c.rect(0, 0, DOC, DOC)
    return c


def incense(c, x=500.0, tip=700.0):
    c.stroke("#4a2f22")
    c.stroke_weight(7)
    c.line(x, 1000, x, tip)
    c.no_stroke()
    c.fill("#2b211c")
    c.rect(x - 70, 960, 140, 40)
    c.fill(255, 140, 60)
    c.circle(x, tip, 9)
    return (x, tip - 4)


def cup(c, x=500.0, rim=640.0, r=150.0):
    c.no_stroke()
    c.fill("#e9e2d6")
    c.rect(x - r, rim, 2 * r, 230, 0, 0, 90, 90)
    c.fill("#d8cfc0")
    c.ellipse(x, rim, 2 * r, 70)
    c.fill("#3b2417")
    c.ellipse(x, rim + 4, 2 * r - 26, 52)
    c.no_fill()
    c.stroke("#e9e2d6")
    c.stroke_weight(26)
    c.arc(x + r + 10, rim + 100, 110, 130, -1.4, 1.4)
    c.no_stroke()
    return dd.smoke_ring((x, rim), r * 0.8, radius_y=18)


def chimney(c, x=430.0, top=760.0, w=110.0):
    c.no_stroke()
    c.fill("#2d2b33")
    c.rect(0, 900, DOC, 100)
    c.fill("#5a3b33")
    c.rect(x - w / 2, top, w, 1000 - top)
    c.fill("#3e2924")
    c.rect(x - w / 2 - 12, top - 18, w + 24, 26)
    return dd.smoke_line([(x - w / 2 + 10, top - 22), (x + w / 2 - 10, top - 22)])


def trees(px: int = CELL, ink: str = "#07090d"):
    """Silhouetted trunks and canopies on a transparent layer."""
    t = dd.Canvas(DOC, DOC, density=_d(px))
    t.no_stroke()
    t.fill(ink)
    rng = np.random.default_rng(4)
    for x, w in [(90, 46), (250, 34), (420, 58), (610, 30), (760, 50), (930, 40)]:
        t.rect(x - w / 2, 0, w, 1000)
        for _ in range(6):
            t.circle(x + rng.normal(0, 80), rng.uniform(-60, 300), rng.uniform(40, 120))
    t.rect(0, 900, DOC, 100)
    return t


def sphere(c, x=500.0, y=430.0, r=150.0):
    c.no_stroke()
    c.fill(c.radial_gradient(x - r * 0.35, y - r * 0.4, r * 1.5, ["#f4d2a8", "#b8643c", "#3a1a12"]))
    c.circle(x, y, 2 * r)
    return field(c, lambda gx, gy: np.clip((r + 4 - np.hypot(gx - x, gy - y)) * c.density * 0.5 + 0.5, 0, 1))


def field(c, fn):
    """A Field on the canvas grid from a numpy function of document x and y."""
    xs = (np.arange(c.pixel_width) + 0.5) / c.density
    ys = (np.arange(c.pixel_height) + 0.5) / c.density
    gx, gy = np.meshgrid(xs, ys)
    return dd.Field(np.asarray(fn(gx, gy), np.float32), extent=(0.0, 0.0, c.width, c.height))


# ---------------------------------------------------------------------------
# Cells


def _heart_points(cx: float = 500.0, cy: float = 700.0, scale: float = 11.5, n: int = 96):
    """Parametric heart contour in document coordinates (y down)."""
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    hx = 16.0 * np.sin(th) ** 3
    hy = -(13.0 * np.cos(th) - 5.0 * np.cos(2.0 * th) - 2.0 * np.cos(3.0 * th) - np.cos(4.0 * th))
    return [(float(cx + scale * x), float(cy + scale * y)) for x, y in zip(hx, hy)]


def hero_dark():
    """Top row: iconic smoke forms studied cleanly on dark/black backgrounds."""
    out = []

    c = canvas("#040507")
    c.smoke(
        sources=[(500, 965)],
        kind="wisps",
        t=3.4,
        light_angle=-2.5,
        light_color="#f5f8ff",
        ambient="#323844",
    )
    out.append(("wisps on black", c))

    c = canvas("#040507")
    c.smoke(
        sources=[
            dd.smoke_point((445, 965), emission=0.95),
            dd.smoke_point((545, 965), emission=0.85, temperature=1.15),
        ],
        kind="wisps",
        t=4.2,
        turbulence=0.58,
        light_angle=-0.6,
        light_color="#e8f2ff",
        ambient="#262c38",
        seed=7,
    )
    out.append(("curling twin wisps", c))

    c = canvas("#040507")
    c.smoke(
        sources=[dd.smoke_ring((500, 845), 118, radius_y=52, size=30, start=0.0, stop=0.35, roll=1.0)],
        kind="wisps",
        t=2.0,
        rise=160,
        spread=0.015,
        life=6.0,
        opacity=2.25,
        light_angle=-2.2,
        light_color="#fff7ea",
        ambient="#2b313e",
        backlight=1.25,
        backlight_position=(500, 450),
        backlight_color="#d8e6ff",
    )
    out.append(("smoke ring on black", c))

    c = canvas("#040507")
    c.smoke(
        sources=[dd.smoke_ring((500, 910), 56, radius_y=26, size=18, roll=1.0)],
        kind="wisps",
        t=4.6,
        rise=155,
        spread=0.015,
        life=5.8,
        opacity=2.2,
        light_angle=-2.1,
        light_color="#f7f9ff",
        ambient="#29303c",
        backlight=0.8,
        backlight_position=(500, 360),
        backlight_color="#cde0ff",
    )
    out.append(("rising smoke rings", c))

    c = canvas("#050608")
    c.smoke(
        sources=[dd.smoke_line([(430, 955), (570, 955)], size=52)],
        kind="billows",
        t=4.0,
        wind=35,
        color="#d4d8e0",
        light_angle=-2.35,
        light_color="#fff4e4",
        ambient="#1f2530",
        shadow=1.65,
        backlight=1.3,
        backlight_position=(520, 420),
        backlight_color="#dce8ff",
    )
    out.append(("billows on black", c))

    c = canvas("#040507")
    heart = _heart_points(500.0, 720.0, scale=11.5, n=96)
    c.smoke(
        sources=dd.smoke_path(heart, closed=True, emission=0.22, size=5.0, start=0.0, stop=0.75),
        kind="wisps",
        t=1.15,
        rise=145,
        turbulence=0.58,
        laminar=40,
        spread=0.040,
        puff=0.72,
        opacity=1.75,
        light_angle=-2.2,
        light_color="#f4f8ff",
        ambient="#2a303b",
    )
    out.append(("rising smoke heart", c))
    return out


def characters():
    out = []
    c = canvas("#121419", "#24272f")
    src = incense(c)
    c.smoke(sources=[src], kind="wisps", t=3.0)
    out.append(("wisps: incense", c))

    c = canvas("#a9bdd0", "#d9d4cc")
    src = chimney(c)
    c.smoke(sources=[src], kind="billows", t=4.0, wind=70)
    out.append(("billows: chimney", c))

    c = canvas("#2d2a2a", "#4a4340")
    src = cup(c)
    c.smoke(sources=[src], kind="steam", t=2.0, ambient="#6f6a66")
    out.append(("steam: coffee", c))

    c = canvas("#0f1626", "#2a3346")
    c.no_stroke()
    c.fill("#0a0d14")
    c.ellipse(250, 900, 900, 380)
    c.ellipse(820, 940, 800, 320)
    c.fill("#fff6d6")
    c.circle(760, 180, 70)
    c.fog(kind="ground", t=0.0, top=640, height=150, color="#aab4c6", density=2.4)
    out.append(("ground fog: night", c))

    c = canvas("#4a7fc1", "#b9d3ea")
    c.clouds(t=0.0, coverage=0.55, seed=3)
    out.append(("clouds: cumulus", c))

    c = canvas("#d9cbb3", "#efe7da")
    src = chimney(c, x=520)
    c.smoke(sources=[src], kind="billows", t=4.0, color="#2f2b29", wind=-40, opacity=4.5)
    out.append(("soot: black smoke", c))
    return out


def times():
    out = []
    for t in (0.4, 1.0, 2.0, 3.5, 6.0, 10.0):
        c = canvas("#9fb3c6", "#d5d2cb")
        src = chimney(c, x=500)
        c.smoke(sources=[dd.smoke_line([(455, 738), (545, 738)], start=0.0)], kind="billows", t=t, wind=40)
        out.append((f"t = {t:g} s", c))
        _ = src
    return out


def colored_and_lit():
    out = []
    c = canvas("#1b2a1d", "#3c4a33")
    c.smoke(sources=[dd.smoke_point((420, 930), size=60)], kind="billows", t=3.0, color="#e0408f", opacity=3.0,
            ambient="#4a3f55", wind=50)
    out.append(("colored: magenta", c))

    c = canvas("#16181f", "#24242c")
    c.smoke(sources=[dd.smoke_point((360, 940), size=50)], kind="billows", t=3.0, color="#3ac2c0",
            light_color="#ffb070", ambient="#304468", shadow=1.2)
    out.append(("teal under warm light", c))

    c = canvas("#050608", "#0d0f14")
    c.no_stroke()
    c.fill(255, 226, 170)
    c.circle(500, 330, 36)
    c.smoke(sources=[(500, 960)], kind="wisps", t=3.0, backlight=2.5, backlight_position=(500, 330),
            ambient="#101218", light_color="#202020")
    out.append(("wisps backlit", c))

    c = canvas("#2c1a2e", "#e08a4a")
    c.smoke(sources=[dd.smoke_point((480, 1000), size=70)], kind="billows", t=4.0, backlight=2.0,
            backlight_position=(520, 420), color="#8d8a86", ambient="#3a2a40", light_color="#ffb070")
    out.append(("billows against sunset", c))

    c = canvas("#0c0e12", "#181b22")
    src = incense(c, x=420)
    c.smoke(sources=[src], kind="wisps", t=5.0, turbulence=0.9, light_angle=-0.3, light_color="#7fb6ff",
            ambient="#3a1f14", color="#ffffff")
    out.append(("wisps, blue key light", c))

    c = canvas("#5f7489", "#a3a9ad")
    c.no_stroke()
    c.fill("#3a3f45")
    c.rect(0, 860, DOC, 140)
    c.smoke(sources=[dd.smoke_line([(380, 860), (620, 860)], size=30)], kind="steam", t=2.0, opacity=1.6, shadow=1.2,
            wind=-50)
    out.append(("steam vent", c))
    return out


def obstacles():
    out = []
    c = canvas("#1a1d24", "#2a2e38")
    ob = sphere(c)
    c.smoke(sources=[dd.smoke_point((500, 980), size=40)], kind="billows", t=4.0, obstacle=ob, texture=0.6)
    sphere(c)  # drawn again on top: the smoke passes behind its silhouette edges
    out.append(("billows around a ball", c))

    c = canvas("#101216", "#1d2027")
    ob2 = sphere(c, x=500, y=420, r=110)
    c.smoke(sources=[(500, 960)], kind="wisps", t=4.0, obstacle=ob2, turbulence=0.35, laminar=150)
    sphere(c, x=500, y=420, r=110)
    out.append(("wisps parting round a ball", c))

    c = canvas("#2a2f39", "#3c4250")
    shelf = field(c, lambda x, y: ((np.abs(y - 420) < 22) & (x > 180) & (x < 820)).astype(np.float32))
    c.smoke(sources=[dd.smoke_point((450, 980), size=45)], kind="billows", t=5.0, obstacle=shelf)
    c.no_stroke()
    c.fill("#6b4a34")
    c.rect(180, 398, 640, 44)
    out.append(("pooling under a shelf", c))

    c = canvas("#6f8fae", "#c8d2d8")
    src = chimney(c, x=260)
    c.smoke(sources=[src], kind="billows", t=4.0, wind=220, turbulence=0.6)
    out.append(("strong wind", c))
    return out


def fog_cells():
    out = []
    c = canvas("#0b1018", "#141b26")
    t = trees()
    c.image(t, 0, 0)
    c.fog(kind="mist", t=0.0, density=0.6, color="#4a5566", light_position=(860, -120), occluder=t, shafts=2.6,
          dust=0.6)
    out.append(("shafts through trees", c))

    c = canvas("#151312", "#1f1c1a")
    wall = np.ones((c.pixel_height, c.pixel_width), np.float32)
    k = c.density
    for (x0, y0) in [(600, 120), (735, 120), (600, 255), (735, 255)]:
        wall[int(y0 * k):int((y0 + 120) * k), int(x0 * k):int((x0 + 120) * k)] = 0.0
    c.no_stroke()
    c.fill("#f6e7c4")
    for (x0, y0) in [(600, 120), (735, 120), (600, 255), (735, 255)]:
        c.rect(x0, y0, 120, 120)
    occ = dd.Field(wall, extent=(0.0, 0.0, DOC, DOC))
    c.fog(kind="haze", t=0.0, density=0.45, color="#3a3430", light_position=(1100, -250), occluder=occ, shafts=4.0,
          dust=0.8, light_color="#ffe2a8")
    out.append(("window light in haze", c))

    c = canvas("#26303b", "#5a6878")
    c.no_stroke()
    c.fill("#1b232c")
    c.ellipse(500, 1000, 1400, 500)
    c.fog(kind="mist", t=0.0, density=0.9, patchiness=0.9, color="#c3ccd6")
    out.append(("patchy mist", c))

    c = canvas("#4a7fc1", "#dfe6ea")
    c.clouds(kind="stratus", t=0.0, coverage=0.6, bottom=700, seed=5)
    out.append(("clouds: stratus", c))

    c = canvas("#2d5fa6", "#9ec3e6")
    c.clouds(kind="cirrus", t=0.0, coverage=0.65, seed=8)
    out.append(("clouds: cirrus", c))

    c = canvas("#40355a", "#f0a060")
    c.clouds(t=0.0, coverage=0.5, light_angle=-0.15, light_color="#ffb070", shade="#5a4a78", color="#ffe8d0", seed=11)
    out.append(("sunset cumulus", c))
    return out


def shaped():
    out = []
    c = canvas("#0f1014", "#1b1d24")
    c.text_size(250)
    c.text_align("center", "center")
    f = c.text_field("SMOKE", 500, 720)
    c.smoke(sources=dd.smoke_area(f, emission=0.8, size=5, start=0.0, stop=0.5), kind="wisps", t=0.8, spread=0.06,
            turbulence=0.7, laminar=40)
    out.append(("text puffed out", c))

    c = canvas("#0f1014", "#1b1d24")
    c.text_size(250)
    c.text_align("center", "center")
    paths = c.text_paths("SMOKE", 500, 760)
    c.smoke(sources=paths, t=2.5)
    c.fill("#d06a2c")
    c.text("SMOKE", 500, 760)
    out.append(("smoke off letters", c))

    c = canvas("#141518", "#22242a")
    c.no_stroke()
    c.fill("#2a1a12")
    c.ellipse(500, 860, 300, 90)
    c.smoke(sources=dd.smoke_ring((500, 850), 130, radius_y=36, emission=0.06), kind="wisps", t=3.0, puff=0.7, spread=0.07)
    out.append(("ring of embers", c))

    c = canvas("#1a1c22", "#2b2e37")
    c.no_fill()
    c.stroke("#4b3426")
    c.stroke_weight(10)
    pts = [(500 + 26 * a * np.cos(a), 860 + 9 * a * np.sin(a)) for a in np.linspace(0.6, 14, 120)]
    c.begin_shape()
    for x, y in pts:
        c.vertex(x, y)
    c.end_shape()
    c.no_stroke()
    c.fill(255, 140, 60)
    c.circle(*pts[-1], 10)
    c.smoke(sources=[pts[-1]], kind="wisps", t=3.0)
    out.append(("incense coil", c))

    c = canvas("#16130f", "#2e2620")
    c.no_stroke()
    c.fill("#22150c")
    c.rect(150, 880, 700, 120)
    c.smoke(sources=dd.smoke_line([(170, 880), (830, 880)], emission=0.06), kind="wisps", t=3.0, spread=0.07, puff=1.0)
    out.append(("smoldering edge", c))

    c = canvas("#0c0d10", "#15171c")
    pts = [(500 + 300 * np.cos(a), 640 + 120 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 9)[:-1]]
    c.smoke(sources=[dd.smoke_point((x, y), emission=0.8, temperature=0.6 + 0.1 * i) for i, (x, y) in enumerate(pts)],
            kind="wisps", t=3.0)
    out.append(("eight candles", c))
    return out


def behaviors():
    out = []
    c = canvas("#11141c", "#232836")
    c.smoke(sources=[dd.smoke_point((500, 880), size=55, start=0.0, stop=0.30, roll=1.15)], kind="billows", t=1.6,
            turbulence=0.18, spread=0.025, life=5.0, texture=0.35)
    out.append(("rolling vortex puff", c))

    c = canvas("#10131a", "#212633")
    c.smoke(sources=[dd.smoke_ring((500, 880), 46, radius_y=14, size=14, roll=1.0)], kind="wisps", t=4.2,
            turbulence=0.14, spread=0.015, rise=140, life=5.5, opacity=2.2)
    out.append(("traveling smoke rings", c))

    c = canvas("#161922", "#282e3d")
    c.smoke(
        sources=[
            dd.smoke_point((300, 820), size=36, temperature=2.2, emission=1.0),
            dd.smoke_point((700, 340), size=36, temperature=-0.65, emission=1.0),
        ],
        kind="billows",
        t=3.2,
        turbulence=0.35,
        spread=0.045,
        rise=150,
        life=5.0,
        texture=0.45,
    )
    out.append(("hot vs cool smoke", c))

    c = dd.Canvas(DOC, DOC, density=_d())
    c.no_stroke()
    c.fill("#f4f2ee")
    c.rect(0, 0, 334, DOC)
    c.fill("#7a8088")
    c.rect(334, 0, 333, DOC)
    c.fill("#0e1015")
    c.rect(667, 0, 333, DOC)
    lyr = dd.Layer(DOC, DOC, density=_d())
    lyr.smoke(sources=[dd.smoke_line([(120, 880), (880, 880)], size=45)], kind="steam", t=2.0, opacity=1.2,
              color="#dde1e8", ambient="#8a909a")
    lyr.smoke(sources=[(180, 930), (500, 930), (820, 930)], kind="wisps", t=3.0, color="#6d7480",
              ambient="#484e58", opacity=2.0)
    c.image(lyr, 0, 0)
    out.append(("alpha: light & dark", c))
    return out


def sheet():
    cells = hero_dark() + characters() + times() + colored_and_lit() + obstacles() + fog_cells() + shaped() + behaviors()
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=6, cell=CELL, title=TITLE)


# ---------------------------------------------------------------------------
# Sweeps and benchmarks

_SRC = [(500.0, 950.0)]

#: Arguments for sweeps and benchmarks.
ARGS = {
    "smoke": {"sources": _SRC},
    "smoke_point": {"center": (500, 900)},
    "smoke_line": {"x1": 300, "y1": 900, "x2": 700, "y2": 900},
    "smoke_ring": {"center": (500, 800), "radius": 100},
    "smoke_path": {"points": [(300, 900), (500, 850), (700, 900)]},
    "smoke_area": {"field": dd.Field(np.ones((8, 8), np.float32), extent=(400.0, 850.0, 200.0, 100.0))},
    "fog": {"light_x": 800, "light_y": -100, "dust": 0.4},
}

#: Source constructors draw nothing on their own.
SKIP_SWEEP = ("smoke_point", "smoke_line", "smoke_ring", "smoke_path", "smoke_area")

#: Benchmark targets at 1024 x 1024 (ms): wisps (the default smoke) 300; fog and
#: clouds as materials; source constructors are a Python call.
TARGETS = {"smoke": 300.0, **{n: 5.0 for n in ("smoke_point", "smoke_line", "smoke_ring", "smoke_path", "smoke_area")}}


@dd.program(size=(1000, 1000))
def wisps(p, t: float = 3.0):
    p.background("#121419")
    p.smoke(sources=[(500, 960)], kind="wisps", t=t)


@dd.program(size=(1000, 1000))
def billows(p, t: float = 4.0):
    p.background("#9fb3c6")
    p.smoke(sources=[dd.smoke_line([(440, 960), (560, 960)])], kind="billows", t=t, wind=60, shadow=1.5)


@dd.program(size=(1000, 1000))
def shafts(p, t: float = 0.0):
    p.background("#0b1018")
    p.fog(kind="mist", t=t, density=0.55, light_position=(860, -120), shafts=1.6, dust=0.5)


#: Showcase programs the benchmark times (targets: wisps 300 ms, billows 800 ms).
PROGRAMS = {"wisps": wisps, "billows": billows, "fog_shafts": shafts}


if __name__ == "__main__":
    from doodla.sheets import save

    save(sheet(), "out/sheets/smoke.png")
