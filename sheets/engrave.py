"""Engraving, hatching and stipple: a portrait and a landscape photograph rendered
every way; the common jobs as one call each (with a certificate border); a banknote
vignette inside guilloche ornament; close-ups at high density;
and a shaded sphere (a Field) hatched to show its form.

Every cell is an ordinary program: the photograph is drawn into an offscreen layer
and handed to the op as ``source``; the op inks lines onto the paper.
"""

import numpy as np
from _common import dd, grid, inputs

TITLE = "engrave"
PX = 640  # cell size in pixels
SIDE = 4.0  # cell size in inches
PAPER = "#f7f3ea"

PHOTOS = {"portrait": "pearl-earring", "landscape": "blue-marble"}

STYLES = [
    ("engrave, form lines", "engrave", {}),
    ("engrave, across the form", "engrave", dict(lines="across")),
    ("engrave, parallel, 3 layers", "engrave", dict(lines="parallel", layers=3, angle="-35deg")),
    ("engrave, dot-and-lozenge", "engrave", dict(lines="parallel", layers=2, dots=1.0, angle="-30deg")),
    ("engrave, wavy lines", "engrave", dict(lines="parallel", layers=1, wave=0.7, angle="0deg")),
    ("engrave, concentric", "engrave", dict(lines="concentric", layers=1, weight=0.9)),
    ("pen and ink, cross-hatching", "pen_ink", {}),
    ("pen and ink, contour hatching", "pen_ink", dict(style="contour")),
    ("pen and ink, scribble", "pen_ink", dict(style="scribble", outline=0.3)),
    ("stipple", "stipple", {}),
    ("woodcut", "carve", {}),
    ("linocut", "carve", dict(style="linocut")),
    ("spiral, one line", "line_screen", dict(layout="spiral")),
    ("line screen, wave", "line_screen", dict(modulate="wave", amplitude=1.2)),
    ("line screen, displaced", "line_screen", dict(modulate="displace", amplitude=1.6, spacing="0.07in")),
]


def _photo(name, px=1400):
    return inputs.photo(name, px)


#: Spacing for 4-inch cells, finer than each op's default (which suits a page).
FINE = {"engrave": "0.03in", "pen_ink": "0.04in", "stipple": "0.022in", "carve": "0.075in",
        "line_screen": "0.032in"}


def styled(photo, op, kw, size=(f"{SIDE}in", f"{SIDE}in")):
    """A program that renders the photograph ``photo`` with ``op``."""
    kw = {"spacing": FINE[op], **kw}

    @dd.program(size=size)
    def prog(p, seed: int = 3):
        g = p.create_graphics(p.width, p.height)
        g.image(_photo(photo), 0, 0, p.width, p.height, fit="cover")
        p.background(PAPER)
        getattr(p, op)(g, **kw)

    return prog


def full(prog):
    return dd.render(prog, width=PX, facts=False).layer


def zoom(prog, cx, cy, inches, px=PX):
    """The region ``inches`` wide centered at (cx, cy) (fractions of the cell),
    rendered ``px`` pixels across."""
    w = inches * 72
    x, y = cx * SIDE * 72 - w / 2, cy * SIDE * 72 - w / 2
    return dd.render(prog, density=px / w, region=(x, y, w, w), facts=False).layer


def every_way():
    cells, labels = [], []
    for kind, name in PHOTOS.items():
        for label, op, kw in STYLES:
            cells.append(full(styled(name, op, kw)))
            labels.append(f"{kind}: {label}")
    return grid(cells, labels, cols=5, cell=PX,
                title="A portrait and a landscape photograph, every way (4 x 4 in cells)")


def closeups():
    specs = [
        ("engraved face, across the form, 3x", "engrave", dict(lines="across"), (0.4, 0.4, 1.35)),
        ("dot-and-lozenge, 3x", "engrave", dict(lines="parallel", layers=2, dots=1.0, angle="-30deg"),
         (0.4, 0.4, 1.35)),
        ("cross-hatching, 3x", "pen_ink", {}, (0.4, 0.4, 1.35)),
        ("stipple, 3x", "stipple", {}, (0.4, 0.4, 1.35)),
        ("woodcut, 2x", "carve", {}, (0.42, 0.45, 2.0)),
        ("one-line spiral, 3x", "line_screen", dict(layout="spiral"), (0.4, 0.4, 1.35)),
        ("contour hatching, 3x", "pen_ink", dict(style="contour"), (0.4, 0.4, 1.35)),
        ("linocut, 2x", "carve", dict(style="linocut"), (0.42, 0.45, 2.0)),
        ("clouds, form lines, 3x", "engrave", {"_photo": "blue-marble"}, (0.45, 0.45, 1.35)),
        ("clouds, scribble, 3x", "pen_ink", {"_photo": "blue-marble", "style": "scribble", "outline": 0.3},
         (0.45, 0.45, 1.35)),
    ]
    cells, labels = [], []
    for label, op, kw, (cx, cy, inches) in specs:
        kw = dict(kw)
        photo = kw.pop("_photo", "pearl-earring")
        cells.append(zoom(styled(photo, op, kw), cx, cy, inches))
        labels.append(label)
    return grid(cells, labels, cols=5, cell=PX, title="Close-ups at high density: the same programs, rendered finer")


# ---------------------------------------------------------------------------
# The common jobs, one call each, at the ops' own defaults.


def one_call(photo, op, kw):
    """A program that renders ``photo`` with a single call of ``op`` at its defaults."""

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def prog(p, seed: int = 3):
        g = p.create_graphics(p.width, p.height)
        g.image(_photo(photo), 0, 0, p.width, p.height, fit="cover")
        p.background(PAPER)
        getattr(p, op)(g, **kw)

    return prog


CERT_INK = "#3a2a1c"


@dd.program(size=("5.5in", "4.25in"))
def certificate(p, seed: int = 4):
    """A certificate: one guilloche call for the border and its corner rosettes."""
    p.background("#f6efdc")
    p.guilloche(shape="certificate", size="0.4in", count=8, waves=18, twist=0.3, width=0.25, color=CERT_INK)
    p.no_stroke()
    p.fill(CERT_INK)
    p.text_font("serif")
    p.text_weight(700)
    p.text_align("center", "center")
    p.text_size(p.height * 0.1)
    p.text("CERTIFICATE", p.width / 2, p.height * 0.4)
    p.text_weight(400)
    p.text_size(p.height * 0.045)
    p.text("of one hundred shares", p.width / 2, p.height * 0.56)


def common_jobs():
    specs = [
        ('engrave(photo, style="banknote")', "engrave", dict(style="banknote")),
        ("stipple(photo)", "stipple", {}),
        ("carve(photo)", "carve", {}),
        ('line_screen(photo, layout="spiral")', "line_screen", dict(layout="spiral")),
    ]
    cells = [full(one_call("pearl-earring", op, kw)) for _, op, kw in specs]
    labels = [label for label, _, _ in specs]
    cells.append(dd.render(certificate, width=PX, facts=False).layer)
    labels.append('guilloche(shape="certificate")')
    return grid(cells, labels, cols=5, cell=PX, title="The common jobs, one call each, at the defaults")


# ---------------------------------------------------------------------------
# The banknote.

NOTE_INK = "#1f3a2c"


@dd.program(size=("7in", "3.2in"))
def banknote(p, seed: int = 5):
    """A banknote vignette: an engraved portrait in an oval, guilloche rosettes and
    a woven frame, a wavy-line tint behind it all, all in one green ink."""
    w, h = p.width, p.height
    ground = "#eef0e2"
    p.background(ground)
    # A pale tint of fine wavy lines over the whole field.
    tint = dd.Field(np.full((8, 8), 0.14, np.float32), extent=(0.0, 0.0, w, h))
    p.engrave(tint, color="#9fb59a", lines="parallel", layers=1, wave=1.2, wavelength=w / 30, spacing=w / 260,
              angle=0.0)
    # Frame.
    p.guilloche(shape="frame", rect=(w * 0.02, h * 0.04, w * 0.96, h * 0.92), size=h * 0.075, count=18, waves=34,
                twist=0.5, width=0.32, color=NOTE_INK)
    # Rosettes left and right, each with a plain ring for the figure.
    for cx in (w * 0.165, w * 0.835):
        p.guilloche(center=(cx, h * 0.5), radius=h * 0.29, inner=0.4, count=16, waves=18, twist=0.45, width=0.32,
                    color=NOTE_INK)
        p.guilloche(center=(cx, h * 0.5), radius=h * 0.165, inner=0.72, count=10, waves=36, twist=0.0, width=0.25,
                    color=NOTE_INK)
    # The portrait in a crisp oval vignette inside a double-ruled border.
    ox, oy, ow, oh = w * 0.5, h * 0.5, h * 0.47, h * 0.58
    face = p.create_graphics(w, h)
    s = oh * 1.75
    face.image(_photo("pearl-earring"), ox - s * 0.4, oy - s * 0.43, s, s)
    oval = p.create_graphics(w, h)
    oval.no_stroke()
    oval.fill(0)
    oval.ellipse(ox, oy, ow * 0.99, oh * 0.99)
    p.fill(ground)
    p.no_stroke()
    p.ellipse(ox, oy, ow * 1.06, oh * 1.05)
    p.engrave(face, color=NOTE_INK, spacing=h / 170, lines="across", smooth=h / 9, layers=2, cross="55deg",
              dots=0.3, gamma=1.25, mask=oval)
    p.no_fill()
    p.stroke(NOTE_INK)
    p.stroke_weight(0.9)
    p.ellipse(ox, oy, ow * 1.04, oh * 1.035)
    p.stroke_weight(0.4)
    p.ellipse(ox, oy, ow * 1.075, oh * 1.065)
    # Lettering.
    p.no_stroke()
    p.fill(NOTE_INK)
    p.text_font("serif")
    p.text_weight(700)
    p.text_align("center", "center")
    p.text_size(h * 0.068)
    p.text("BANK OF DOODLA", w * 0.5, h * 0.155)
    p.text_size(h * 0.05)
    p.text("ONE HUNDRED", w * 0.5, h * 0.845)
    p.text_size(h * 0.12)
    for cx in (w * 0.165, w * 0.835):
        p.text("100", cx, h * 0.49)


def banknote_section():
    big = 1600
    cells = [dd.render(banknote, width=big, facts=False).layer,
             dd.render(banknote, density=1100 / (1.6 * 72), region=(2.7 * 72, 0.8 * 72, 1.6 * 72, 1.6 * 72),
                       facts=False).layer,
             dd.render(banknote, density=1100 / (1.1 * 72), region=(0.6 * 72, 1.05 * 72, 1.1 * 72, 1.1 * 72),
                       facts=False).layer]
    return grid(cells, ["banknote vignette: engraved portrait, guilloche rosettes and frame, wavy tint",
                        "the portrait, 4x", "a rosette, 6x"], cols=3, cell=(1060, 1060),
                title="Banknote")


# ---------------------------------------------------------------------------
# A field hatched to show form.


def _sphere(p, cx=0.5, cy=0.52, r=0.36):
    """Darkness of a matte sphere lit from the upper left, with a cast shadow."""
    w, h = p.width, p.height

    def f(x, y):
        u, v = (x / w - cx) / r, (y / h - cy) / r
        rr = u * u + v * v
        z = np.sqrt(np.clip(1 - rr, 0, 1))
        light = np.array([-0.5, -0.6, 0.62])
        light = light / np.linalg.norm(light)
        lam = np.clip(u * light[0] + v * light[1] + z * light[2], 0, 1)
        inside = rr < 1
        # Cast shadow on the ground, offset down and right.
        su, sv = (x / w - cx - 0.12) / (r * 1.1), (y / h - cy - 0.33) / (r * 0.35)
        shadow = np.clip(1 - (su * su + sv * sv), 0, 1) ** 0.7 * 0.7
        ground = 0.05 + shadow
        return np.where(inside, 1 - (0.12 + 0.88 * lam), ground)

    n = 600
    xs = (np.arange(n) + 0.5) * w / n
    ys = (np.arange(n) + 0.5) * h / n
    gx, gy = np.meshgrid(xs, ys)
    return dd.Field(f(gx, gy).astype(np.float32), extent=(0.0, 0.0, w, h))


def sphere_program(op, kw):
    @dd.program(size=("3in", "3in"))
    def prog(p, seed: int = 2):
        p.background(PAPER)
        getattr(p, op)(_sphere(p), **kw)

    return prog


@dd.program(size=("3in", "3in"))
def pencil_redraw(p, seed: int = 2):
    """Contour hatching returned as paths (paths=True) and drawn again with the
    stroke engine's pencil, each path's ink width read as pencil pressure."""
    p.background(PAPER)
    spacing = 0.07 * 72
    for path in p.pen_ink(_sphere(p), style="contour", spacing=spacing, outline=0.6, paths=True):
        if len(path) > 1:
            pts = path.copy()
            pts[:, 2] = np.clip(pts[:, 2] / (0.45 * spacing), 0.2, 1.0)
            p.pencil(pts, size="0.6mm")


def form():
    specs = [
        ("the field (darkness)", None, {}),
        ("engrave, form lines", "engrave", dict(spacing="0.05in")),
        ("engrave, across the form", "engrave", dict(spacing="0.05in", lines="across")),
        ("engrave, concentric", "engrave", dict(spacing="0.05in", lines="concentric", layers=1,
                                                center=(0.5 * 216, 0.52 * 216))),
        ("contour hatching", "pen_ink", dict(style="contour", spacing="0.05in")),
        ("cross-hatching", "pen_ink", dict(spacing="0.05in")),
        ("stipple", "stipple", dict(spacing="0.03in")),
        ("woodcut", "carve", dict(spacing="0.07in", contrast=0.3)),
        ("spiral", "line_screen", dict(layout="spiral", spacing="0.04in", center=(0.5 * 216, 0.52 * 216))),
        ("hatching paths redrawn in pencil", "redraw", {}),
    ]
    cells, labels = [], []
    for label, op, kw in specs:
        if op is None:
            @dd.program(size=("3in", "3in"))
            def show(p, seed: int = 2):
                f = _sphere(p).numpy()
                a = np.ones(f.shape + (4,), np.float32)
                a[..., :3] = (1 - f)[..., None]
                p.image(a, 0, 0, p.width, p.height)

            cells.append(dd.render(show, width=PX, facts=False).layer)
        elif op == "redraw":
            cells.append(dd.render(pencil_redraw, width=PX, facts=False).layer)
        else:
            cells.append(dd.render(sphere_program(op, kw), width=PX, facts=False).layer)
        labels.append(label)
    return grid(cells, labels, cols=5, cell=PX, title="A Field hatched to show form: a lit sphere and its shadow")


def sheet():
    from PIL import Image

    sections = [common_jobs(), every_way(), closeups(), banknote_section(), form()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks: each op engraves the portrait (its own picture).

OPS = ["engrave", "pen_ink", "stipple", "carve", "line_screen"]
INPUTS = {**{op: "pearl-earring" for op in OPS}, "guilloche": "paper", "ink_lines": "paper"}


class _Args(dict):
    """ARGS, built on first use so importing the module stays cheap."""

    def get(self, op, default=None):
        if op == "ink_lines":
            t = np.linspace(0, 2 * np.pi, 400)
            return {"paths": [np.stack([500 + (100 + 8 * k) * np.cos(t), 500 + (100 + 8 * k) * np.sin(t),
                                        np.full_like(t, 1 + (k % 5))], 1).astype(np.float32) for k in range(40)]}
        if op == "guilloche":
            return {"center": (500.0, 500.0), "radius": 420.0}
        return super().get(op, default)


ARGS = _Args()
TARGETS = {"engrave": 300.0, "stipple": 500.0, "pen_ink": 300.0, "carve": 300.0, "line_screen": 150.0,
           "guilloche": 150.0, "ink_lines": 100.0}


@dd.program(size=("8in", "8in"))
def engraved_portrait(p, seed: int = 1):
    """The portrait engraved with form lines, two layers and dots, on cream paper."""
    g = p.create_graphics(p.width, p.height)
    g.image(_photo("pearl-earring"), 0, 0, p.width, p.height)
    p.background(PAPER)
    p.engrave(g, layers=2, dots=0.5)


@dd.program(size=("8in", "8in"))
def stippled_earth(p, seed: int = 1):
    """The Earth photograph stippled at 1/40 inch."""
    g = p.create_graphics(p.width, p.height)
    g.image(_photo("blue-marble"), 0, 0, p.width, p.height)
    p.background(PAPER)
    p.stipple(g, spacing="0.025in")


PROGRAMS = {"engraved_portrait": engraved_portrait, "stippled_earth": stippled_earth, "banknote": banknote,
            "certificate": certificate}
