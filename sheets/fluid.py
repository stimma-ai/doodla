"""Showcase for the fluid family: ink drops on dry and wet paper, enamel drips down
an upright board, splatters at three energies, a poured-paint marble, ink blooming
into a wet wash, glossy enamel beads under a studio light, and one pour at six
moments.

Every cell is a real program (``dd.program``) rendered at the cell size, so the
sheet exercises exactly what a model would write.
"""

import numpy as np
from _common import dd, grid

TITLE = "fluid: drops, drips, splatter, pours and blooms"

#: Every cell is three inches square.
INCH = 100.0
DOC = 300.0
PX = 512

MARBLE = ["#13315c", "#f2c14e", "#f78154", "#4d9078", "#faf3dd"]


def cell(fn):
    return dd.program(size=(DOC, DOC), inch=INCH)(fn)


@cell
def drops_dry(p, seed: int = 4):
    p.paper("cold_press")
    sheet = dd.paper_sheet("cold_press", like=p)
    f = dd.fluid(paper=sheet)
    for x, y, s, c, liq in [
        (70, 75, 34, "#1d2236", "ink"),
        (175, 70, 52, "#8a1c2b", "ink"),
        (245, 160, 26, "#1f5fa8", "ink"),
        (90, 205, 44, "#24613a", "watercolor"),
        (195, 225, 30, "#c0532d", "watercolor"),
        (140, 145, 12, "#1d2236", "ink"),
    ]:
        f.drop((x, y), diameter=s, color=c, liquid=liq, pigment=1.0 if liq == "ink" else 0.9)
    f.run(4)
    p.draw_fluid(f)


@cell
def drops_wet(p, seed: int = 4):
    p.paper("cold_press")
    sheet = dd.paper_sheet("cold_press", like=p)
    f = dd.fluid(paper=sheet, paper_wetness=1.0)
    for x, y, s, c in [(80, 85, 30, "#1d2236"), (200, 90, 40, "#8a1c2b"), (110, 205, 34, "#1f5fa8"),
                       (215, 210, 26, "#24613a")]:
        f.drop((x, y), diameter=s, color=c, pigment=1.0)
    f.run(4)
    p.draw_fluid(f)


@cell
def drips(p, seed: int = 2):
    p.background(246, 244, 238)
    f = dd.fluid(absorbency=0, roughness=0.25)
    x = np.linspace(25, 275, 60)
    band = np.stack([x, 48 + 7 * np.sin(x / 19)], 1)
    f.brush(band, tip_width=30, load=0.72, liquid="enamel", color="#b5172b")
    f.run(25, tilt="90deg")
    p.draw_fluid(f)


@cell
def running(p, seed: int = 5):
    p.background(232, 234, 236)
    f = dd.fluid(absorbency=0, roughness=0.35, tilt="70deg", direction="95deg")
    for i, x in enumerate(np.linspace(45, 255, 7)):
        f.drop(list(zip(x + 6 * np.sin(i * 2.1), 50 + 8 * np.cos(i * 1.7))), diameter=20 + 7 * (i % 3), liquid="enamel",
               color=["#1d3f72", "#c0392b", "#f2c14e"][i % 3])
    f.run(40)
    p.draw_fluid(f)


@cell
def strokes(p, seed: int = 3):
    p.background(238, 234, 226)
    f = dd.fluid(absorbency=0.05, roughness=0.2)
    t = np.linspace(0, 1, 50)
    for i, (liq, col, load, visc) in enumerate([("acrylic", "#d1495b", 0.9, 30.0), ("gouache", "#00798c", 0.7, None),
                                                ("enamel", "#edae49", 0.8, None), ("acrylic", "#30638e", 0.4, None)]):
        y = 55 + i * 62
        f.brush(np.stack([30 + 240 * t, y + 12 * np.sin(t * 3 + i)], 1), tip_width=34, load=load, liquid=liq, color=col,
                viscosity=visc)
    f.run(2)
    p.draw_fluid(f)


@cell
def washes(p, seed: int = 3):
    p.paper("cold_press")
    sheet = dd.paper_sheet("cold_press", like=p)
    f = dd.fluid(paper=sheet)
    f.fill(np.array([[30, 30], [270, 40], [260, 150], [40, 140]], float), depth="0.35mm", liquid="watercolor",
           color="#3b5ba5", granulation=0.8)
    f.fill(np.array([[50, 170], [250, 160], [265, 270], [35, 265]], float), depth="0.35mm", liquid="watercolor",
           color="#b5523b")
    f.run(6)
    p.draw_fluid(f)


@cell
def resin_word(p, seed: int = 3):
    p.background(30, 34, 40)
    word = dd.text_field("pour", x=150, y=150, align="center", valign="center", font_size=120, font="display", weight=800)
    f = dd.fluid(absorbency=0, roughness=0.05)
    f.fill(word, depth="1.2mm", liquid="resin", color="#d99a1e", opacity=0.7, pigment=0.6)
    f.run(1)
    p.draw_fluid(f, relief=1.5, environment="softbox")


def splat(energy, angle=None, color="#121212"):
    @cell
    def prog(p, seed: int = 7):
        p.paper("hot_press")
        sheet = dd.paper_sheet("hot_press", like=p)
        f = dd.fluid(paper=sheet)
        x = 150 if angle is None else 95
        f.splatter((x, 150), diameter=250, energy=energy, angle=angle, color=color)
        f.run(1)
        p.draw_fluid(f)

    return prog


@cell
def marble(p, seed: int = 11):
    p.background(242, 240, 236)
    f = dd.fluid(absorbency=0, roughness=0.1)
    t = np.linspace(0, 6 * np.pi, 200)
    r = 10 + 60 * t / t[-1]
    spiral = np.stack([150 + r * np.cos(t), 150 + r * np.sin(t)], 1)
    f.pour(spiral, volume_ml=4.0, duration=8, width=10, color=MARBLE, cycles=10)
    f.run(3, tilt="25deg", direction="30deg")
    f.run(3, tilt="25deg", direction="200deg")
    p.draw_fluid(f, relief=0.6)


@cell
def bloom(p, seed: int = 3):
    p.paper("cold_press")
    sheet = dd.paper_sheet("cold_press", like=p)
    f = dd.fluid(paper=sheet, paper_wetness=1.0)
    f.fill(np.array([[30, 40], [270, 40], [270, 260], [30, 260]], float), depth="0.2mm", liquid="watercolor",
           color="#e0a23a", pigment=0.5)
    f.drop((150, 150), diameter=36, liquid="ink", color="#1b2d6b", pigment=1.2)
    f.drop((85, 95), diameter=18, liquid="water")
    f.drop((220, 200), diameter=22, liquid="ink", color="#7b1d4a", pigment=1.0)
    f.run(5)
    p.draw_fluid(f)


@cell
def beads(p, seed: int = 9):
    p.background(28, 30, 34)
    f = dd.fluid(absorbency=0, roughness=0.05)
    rng = np.random.default_rng(seed)
    colors = ["#d62839", "#f4a259", "#2a9d8f", "#e9c46a", "#f1faee"]
    for i in range(70):
        x, y = rng.uniform(25, 275, 2)
        s = float(rng.uniform(5, 26) * rng.uniform(0.5, 1.0))
        f.drop((x, y), diameter=s, liquid="enamel", wetting=0.15, color=colors[i % len(colors)])
    f.run(1)
    p.draw_fluid(f, relief=1.2, environment="softbox")


def pour_at(t):
    @cell
    def prog(p, seed: int = 1):
        p.background(240, 238, 232)
        f = dd.fluid(absorbency=0, roughness=0.15, tilt="12deg", direction="60deg")
        path = np.array([[80, 70], [150, 120], [210, 110], [240, 200]], float)
        # One three-second pour, looked at t seconds after it starts.
        f.pour(path, volume_ml=2.2, duration=3.0, color=["#c0392b", "#f5f0e1"], cycles=3, wait=False)
        f.run(t)
        p.draw_fluid(f, finish="wet")

    return prog


TIMES = [0.5, 1.0, 2.0, 3.0, 6.0, 15.0]


def render(prog, px=PX):
    return dd.render(prog, width=px).numpy()


def sheet():
    """The showcase as one 5-column grid."""
    cells = [
        ("ink drops, dry cold-press", drops_dry),
        ("ink drops, wet paper", drops_wet),
        ("ink blooming into a wet wash", bloom),
        ("granulating watercolor washes", washes),
        ("splatter, energy 0.15", splat(0.15)),
        ("splatter, energy 0.5", splat(0.5)),
        ("splatter, energy 0.9", splat(0.9)),
        ("flung sideways", splat(0.8, angle=0.15, color="#7a1020")),
        ("enamel drips, upright board", drips),
        ("drops running down a 70 deg board", running),
        ("brush strokes: impasto, gouache, enamel, dry", strokes),
        ("dirty pour in a spiral, tilted", marble),
        ("resin poured into a word", resin_word),
        ("enamel beads on dark glass", beads),
    ]
    cells += [(f"one pour at t = {t:g} s (wet)", pour_at(t)) for t in TIMES]
    return grid([render(prog) for _, prog in cells], [label for label, _ in cells], cols=5, title=TITLE)


@dd.program(size=(1000, 1000))
def splatter_composition(p, seed: int = 3):
    """Five ink splatters and a dozen drops on hot-press paper."""
    p.paper("hot_press")
    sheet = dd.paper_sheet("hot_press", like=p)
    f = dd.fluid(paper=sheet)
    for i, (x, y, e) in enumerate([(250, 260, 0.7), (700, 300, 0.4), (480, 650, 0.9), (220, 780, 0.3),
                                   (800, 760, 0.6)]):
        f.splatter((x, y), diameter=380, energy=e, seed=seed + i)
    rng = np.random.default_rng(seed)
    f.drop(list(zip(rng.uniform(80, 920, 12), rng.uniform(80, 920, 12))), diameter=list(rng.uniform(15, 50, 12)))
    f.run(1)
    p.draw_fluid(f)


@dd.program(size=(1000, 1000))
def drip_composition(p, seed: int = 3):
    """A band of enamel along the top of an upright board, run for 20 seconds."""
    p.background(246, 244, 238)
    f = dd.fluid(absorbency=0)
    x = np.linspace(60, 940, 120)
    f.brush(np.stack([x, 120 + 20 * np.sin(x / 70)], 1), tip_width=90, load=0.9, liquid="enamel", color="#b5172b")
    f.run(20, tilt="90deg")
    p.draw_fluid(f)


@dd.program(size=(1000, 1000))
def full_pour(p, seed: int = 3):
    """A five-color dirty pour in the middle of a 10-inch board, tilted three ways."""
    p.background(242, 240, 236)
    f = dd.fluid(absorbency=0, roughness=0.1)
    f.pour([[500, 500]], volume_ml=40, duration=8, color=MARBLE, cycles=5)
    f.run(5, tilt="25deg", direction="20deg")
    f.run(5, tilt="25deg", direction="160deg")
    f.run(4, tilt="20deg", direction="270deg")
    p.draw_fluid(f)


PROGRAMS = {"splatter_composition": splatter_composition, "drip_composition": drip_composition,
            "full_pour": full_pour}



def _prepared():
    """A fluid on the standard 1000-unit input, for timing draw_fluid alone."""
    f = dd.fluid(like=dd.Layer(1000, 1000, density=0.25), absorbency=0.3)
    for i, (x, y) in enumerate([(300, 300), (700, 350), (500, 700)]):
        f.splatter((x, y), diameter=400, energy=0.6, seed=i)
    f.pour([[500, 500], [600, 520]], volume_ml=6, duration=2, color=["#c0392b", "#f2c14e"])
    f.run(2)
    return f


ARGS = {"draw_fluid": {"fluid": _prepared()._handle}, "fluid_film": {"fluid": _prepared()._handle},
        "fluid.drop": {"center": (500.0, 500.0)}}
INPUTS = {"draw_fluid": "paper"}

#: Targets at 1024 x 1024: drawing a busy sheet is a material (500 ms); making the
#: sheet is a constructor; cover() is a whole pour simulation (3 s).
TARGETS = {"draw_fluid": 500.0, "fluid": 150.0, "fluid.cover": 3000.0}

#: The constructor and the draw op have no numeric parameters worth sweeping on
#: their own; methods are covered by the programs above.
SKIP_SWEEP = ["fluid", "draw_fluid"]
