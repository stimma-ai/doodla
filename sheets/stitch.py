"""Stitching: every cloth; embroidery stitches one by one and together in a
sampler; cross-stitch from a photograph and from a drawn scene; applique edges;
seams; and close-ups at print density where the twist of the floss shows.
"""

import math

import numpy as np
from _common import dd, grid, inputs

TITLE = "stitch"
PX = 440
SIDE = 4.0


def cell(fx, px=PX, size=SIDE):
    @dd.program(size=(f"{size}in", f"{size}in"))
    def prog(p, seed: int = 3):
        p.background(255)
        fx(p)

    return prog


def render(prog, px=PX):
    return dd.render(prog, width=px, facts=False).layer


def petal(cx, cy, a, r0, r1, wd):
    t = np.linspace(0, 1, 40)
    pts = []
    for sgn in (1, -1):
        tt = t if sgn > 0 else t[::-1]
        al = r0 + (r1 - r0) * tt
        ac = np.sin(np.pi * tt) ** 0.8 * wd * sgn
        pts += [(cx + math.cos(a) * u - math.sin(a) * v, cy + math.sin(a) * u + math.cos(a) * v) for u, v in zip(al, ac)]
    return np.array(pts)


def heart(cx, cy, s):
    t = np.linspace(0, 2 * math.pi, 120)
    x = 16 * np.sin(t) ** 3
    y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    return np.stack([cx + x * s, cy + y * s], 1)


def wave(p, y, amp=12, n=80):
    t = np.linspace(0, 1, n)
    return np.stack([p.width * (0.08 + 0.84 * t), y + amp * np.sin(t * 2 * np.pi * 2)], 1)


def flower(p):
    p.fabric("linen")
    cx, cy = p.width * 0.5, p.height * 0.4
    stem = np.array([(cx + 6 * math.sin(t * 3), cy + t * p.height * 0.5) for t in np.linspace(0, 1, 60)])
    p.embroider([stem], stitch="stem", color="#3d6b35")
    p.embroider([petal(cx - 4, cy + p.height * 0.3, math.pi * 0.85, 4, 60, 18),
                 petal(cx + 4, cy + p.height * 0.22, math.pi * 0.15, 4, 55, 16)], stitch="satin", color="#4f8a3c")
    p.embroider([petal(cx, cy, a, 14, 70, 20) for a in np.linspace(0, 2 * math.pi, 7)[:-1]], stitch="satin",
                color="#c23b4a")
    knots = [(cx + r * math.cos(a), cy + r * math.sin(a)) for r in (0, 6, 11)
             for a in np.linspace(0, 2 * math.pi, max(1, int(r)) + 1)[:-1]]
    p.embroider([np.array(knots)], stitch="french_knot", color="#e8b33a")
    m = 18
    border = np.array([(m, m), (p.width - m, m), (p.width - m, p.height - m), (m, p.height - m), (m, m)])
    p.embroider([border], stitch="chain", color="#2f4f7a")


def stitch_rows(p):
    p.fabric("cotton", color="#f2ede2")
    for i, (s, col) in enumerate([("running", "#2f4f7a"), ("back", "#8e2c2c"), ("stem", "#3d6b35"),
                                  ("chain", "#b4762a"), ("french_knot", "#6b2c8f")]):
        y = p.height * (0.14 + 0.18 * i)
        line = wave(p, y)
        if s == "french_knot":
            line = line[::6]
        p.embroider([line], stitch=s, color=col)


def scene(g):
    w, h = g.width, g.height
    g.background("#f3efe4")
    g.no_stroke()
    g.fill("#5b8fd6")
    g.rect(0, 0, w, h * 0.55)
    g.fill("#f6c544")
    g.circle(w * 0.72, h * 0.22, w * 0.22)
    g.fill("#3f8f4a")
    g.ellipse(w * 0.3, h * 0.9, w * 1.2, h * 0.75)
    g.fill("#d8323a")
    for x in (0.25, 0.45, 0.62):
        g.circle(w * x, h * 0.8, w * 0.08)


def xs_photo(p):
    g = p.create_graphics(p.width, p.height)
    g.image(inputs.photo("pearl-earring", 600), 0, 0, p.width, p.height, fit="cover")
    p.cross_stitch(g, count=18, colors=14, skip=0)


def xs_scene(p):
    g = p.create_graphics(p.width, p.height)
    scene(g)
    p.cross_stitch(g, count=12, colors=8)


CLOTH = [(k, cell((lambda k: lambda p: p.fabric(k))(k))) for k in
         ["linen", "cotton", "aida", "denim", "canvas", "felt", "silk"]]
CLOTH.append(("denim, count 20 (close weave seen large)", cell(lambda p: p.fabric("denim", count=20))))

WORK = [
    ("sampler: satin, stem, knots, chain", cell(flower)),
    ("running, back, stem, chain, knots", cell(stitch_rows)),
    ("satin, one shape, silk sheen", cell(lambda p: (p.fabric("linen"),
                                                     p.embroider([heart(p.width / 2, p.height / 2, 8)], color="#7a2f6b",
                                                                 sheen=0.9)))),
    ("satin at 30 degrees", cell(lambda p: (p.fabric("cotton", color="#20324f"),
                                             p.embroider([heart(p.width / 2, p.height / 2, 8)], color="#e8c35a",
                                                         angle="30deg")))),
    ("cross_stitch of the portrait", cell(xs_photo)),
    ("cross_stitch of a drawn scene", cell(xs_scene)),
    ("cross_stitch, no backstitch", cell(lambda p: (lambda g: (scene(g), p.cross_stitch(g, count=10, colors=6,
                                                                                          backstitch=False)))(
        p.create_graphics(p.width, p.height)))),
    ("cross_stitch on linen-colored aida", cell(lambda p: (lambda g: (scene(g), p.cross_stitch(
        g, count=14, fabric_color="#e3d6bd")))(p.create_graphics(p.width, p.height)))),
]

PATCH = [
    ("applique blanket on denim", cell(lambda p: (p.fabric("denim"), p.applique(heart(p.width / 2, p.height / 2, 7))))),
    ("satin edge on linen", cell(lambda p: (p.fabric("linen"), p.applique(heart(p.width / 2, p.height / 2, 7),
                                                                          edge="satin", color="#2f6f73",
                                                                          thread_color="#1d3f42")))),
    ("zigzag, felt patch", cell(lambda p: (p.fabric("canvas"), p.applique(heart(p.width / 2, p.height / 2, 7),
                                                                          edge="zigzag", kind="felt",
                                                                          color="#d4a73a", thread_color="#5a3a1a")))),
    ("raw edge", cell(lambda p: (p.fabric("linen"), p.applique(heart(p.width / 2, p.height / 2, 7), edge="raw",
                                                               color="#8e2c2c")))),
    ("turned edge, printed patch", cell(lambda p: (p.fabric("cotton"), (lambda g: (
        g.image(inputs.photo("blue-marble", 500), 0, 0, p.width, p.height, fit="cover"),
        p.applique(heart(p.width / 2, p.height / 2, 7), edge="turned", source=g)))(p.create_graphics(p.width, p.height))))),
    ("seam: running", cell(lambda p: (p.fabric("linen"), p.seam(wave(p, p.height / 2), style="running")))),
    ("seams: jeans topstitching", cell(lambda p: (p.fabric("denim"),
                                                   p.seam([(0, p.height * 0.35), (p.width, p.height * 0.4)],
                                                          style="topstitch"),
                                                   p.seam([(p.width * 0.6, 0), (p.width * 0.55, p.height)],
                                                          style="topstitch")))),
    ("seams: zigzag, blanket, herringbone", cell(lambda p: (p.fabric("cotton", color="#e9e2d0"),
                                                             p.seam(wave(p, p.height * 0.25, 6), style="zigzag",
                                                                    color="#2f4f7a"),
                                                             p.seam(wave(p, p.height * 0.5, 6), style="blanket",
                                                                    color="#8e2c2c"),
                                                             p.seam(wave(p, p.height * 0.75, 6), style="herringbone",
                                                                    color="#3d6b35")))),
]


def zoom(prog, cx, cy, inches, px=PX):
    w = inches * 72
    x, y = cx * SIDE * 72 - w / 2, cy * SIDE * 72 - w / 2
    return dd.render(prog, density=px / w, region=(x, y, w, w), facts=False).layer


def closeups():
    cases = [
        ("satin and knots, 0.8 in", WORK[0][1], 0.5, 0.4, 0.8),
        ("cross-stitch on aida, 0.6 in", WORK[5][1], 0.3, 0.75, 0.6),
        ("blanket stitch, 0.6 in", PATCH[0][1], 0.3, 0.27, 0.6),
        ("denim and topstitch, 0.6 in", PATCH[6][1], 0.3, 0.37, 0.6),
        ("linen, 0.5 in", CLOTH[0][1], 0.5, 0.5, 0.5),
        ("aida, 0.5 in", CLOTH[2][1], 0.5, 0.5, 0.5),
        ("stem and chain, 0.6 in", WORK[1][1], 0.4, 0.5, 0.6),
        ("felt, 0.5 in", CLOTH[5][1], 0.5, 0.5, 0.5),
    ]
    cells = [zoom(pr, cx, cy, w) for _, pr, cx, cy, w in cases]
    return grid(cells, [c[0] for c in cases], cols=4, cell=PX, title="close-ups at print density")


def section(title, cases):
    return grid([render(pr) for _, pr in cases], [n for n, _ in cases], cols=4, cell=PX, title=title)


def sheet():
    from PIL import Image

    sections = [section("cloth", CLOTH), section("embroidery and cross-stitch", WORK),
                section("applique and seams", PATCH), closeups()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks.


class _Args(dict):
    def get(self, op, default=None):
        t = np.linspace(0, 1, 120)
        if op == "embroider":
            a = np.linspace(0, 2 * np.pi, 80)
            return {"paths": [np.stack([500 + 300 * np.cos(a), 500 + 220 * np.sin(a)], 1).astype(np.float32)]}
        if op == "applique":
            return {"shape": heart(500, 500, 22).astype(np.float32)}
        if op == "seam":
            return {"path": np.stack([80 + 840 * t, 500 + 60 * np.sin(t * 2 * np.pi)], 1).astype(np.float32)}
        if op == "cross_stitch":
            return {"count": 14}
        return super().get(op, default)


ARGS = _Args()
INPUTS = {"cross_stitch": "pearl-earring", "fabric": "paper", "embroider": "paper", "applique": "paper", "seam": "paper"}
TARGETS = {"fabric": 150.0, "embroider": 150.0, "cross_stitch": 300.0, "applique": 200.0, "seam": 60.0}
PROGRAMS = {"sampler": cell(flower), "cross_stitch_portrait": cell(xs_photo)}
