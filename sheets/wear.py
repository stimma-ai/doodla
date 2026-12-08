"""Wear and aging: every op on a printed card, a full-bleed card and a photo print;
the four one-call styles; close-ups at print density; wear on one layer of art
(erased through to the paper below); and strength given as a Field.
"""

from _common import dd, grid, inputs

TITLE = "wear"
PX = 440
W_IN, H_IN = 4.0, 5.0


def card(p):
    p.background("#f4efe3")
    p.no_stroke()
    p.fill("#c8372d")
    p.rect(p.width * 0.08, p.height * 0.08, p.width * 0.84, p.height * 0.34)
    p.fill("#1f4e8c")
    p.circle(p.width * 0.5, p.height * 0.62, p.width * 0.36)
    p.fill("#f2c230")
    p.rect(p.width * 0.08, p.height * 0.82, p.width * 0.84, p.height * 0.08)
    p.fill("#1b1b1b")
    p.text_size(p.width * 0.11)
    p.text_align("center", "center")
    p.text_font("display")
    p.text("ATLAS", p.width * 0.5, p.height * 0.25)


def bleed(p):
    p.background("#24456e")
    p.no_stroke()
    p.fill("#e9b949")
    p.circle(p.width * 0.5, p.height * 0.45, p.width * 0.5)
    p.fill("#f4efe3")
    p.text_size(p.width * 0.13)
    p.text_align("center", "center")
    p.text_font("display")
    p.text("ACE", p.width * 0.5, p.height * 0.82)


def photo(p):
    p.background("#f7f4ee")
    m = p.width * 0.07
    p.image(inputs.photo("pearl-earring", 900), m, m, p.width - 2 * m, p.height - 2 * m, fit="cover")


def prog(base, fx, seed=3):
    @dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
    def program(p, seed: int = seed):
        base(p)
        fx(p)

    return program


OPS = [
    ("scuffs (abrasion)", card, lambda p: p.scuffs(count=8)),
    ("scuffs dark", card, lambda p: p.scuffs("dark", count=6)),
    ("scuffs scratches", photo, lambda p: p.scuffs("scratches", count=10)),
    ("creases (crumple)", card, lambda p: p.creases()),
    ("creases quarters", photo, lambda p: p.creases("quarters")),
    ("creases thirds", bleed, lambda p: p.creases("thirds", strength=1.0)),
    ("stains coffee, center=", card, lambda p: p.stains("coffee", center=(p.width * 0.55, p.height * 0.5))),
    ("stains tea", photo, lambda p: p.stains("tea")),
    ("stains wine", photo, lambda p: p.stains("wine", count=1)),
    ("stains water", card, lambda p: p.stains("water", count=2)),
    ("stains grease", bleed, lambda p: p.stains("grease", count=4)),
    ("fade 0.7", card, lambda p: p.fade(0.7)),
    ("foxing 0.7", photo, lambda p: p.foxing(0.7)),
    ("sun_bleach, covered by a mat", card,
     lambda p: p.sun_bleach(covered=(p.width * 0.12, p.height * 0.12, p.width * 0.76, p.height * 0.76))),
    ("sun_bleach from the right", photo, lambda p: p.sun_bleach()),
    ("edge_wear", bleed, lambda p: p.edge_wear()),
]

STYLES = [
    ("wear handled", bleed, lambda p: p.wear()),
    ("wear attic, age 0.8", photo, lambda p: p.wear(style="attic", age=0.8)),
    ("wear sunlit, age 0.9", card, lambda p: p.wear(style="sunlit", age=0.9)),
    ("wear pocket, age 0.8", photo, lambda p: p.wear(style="pocket", age=0.8)),
]


def render(prg, px=PX):
    return dd.render(prg, width=px, facts=False).layer


def zoom(prg, cx, cy, inches, px=PX):
    w = inches * 72
    x = min(max(cx * W_IN * 72 - w / 2, 0), W_IN * 72 - w)
    y = min(max(cy * H_IN * 72 - w / 2, 0), H_IN * 72 - w)
    return dd.render(prg, density=px / w, region=(x, y, w, w), facts=False).layer


def ops():
    cells = [render(prog(b, f)) for _, b, f in OPS]
    return grid(cells, [n for n, _, _ in OPS], cols=4, cell=(PX, int(PX * 1.25)), title="wear: one op at a time")


def styles():
    cells = [render(prog(b, f)) for _, b, f in STYLES]
    return grid(cells, [n for n, _, _ in STYLES], cols=4, cell=(PX, int(PX * 1.25)), title="wear: one call")


def closeups():
    cases = [
        ("abrasion, 1 in", prog(card, lambda p: p.scuffs(count=8)), 0.5, 0.25, 1.0),
        ("crease on red, 0.8 in", prog(card, lambda p: p.creases()), 0.5, 0.27, 0.8),
        ("coffee tide line, 1 in", prog(card, lambda p: p.stains("coffee", center=(p.width * 0.55, p.height * 0.5))),
         0.25, 0.5, 1.0),
        ("worn corner, 0.6 in", prog(bleed, lambda p: p.edge_wear()), 0.0, 0.0, 0.6),
        ("foxing, 1 in", prog(photo, lambda p: p.foxing(0.7)), 0.4, 0.25, 1.0),
        ("fold through a photo, 1 in", prog(photo, lambda p: p.creases("quarters")), 0.5, 0.5, 1.0),
        ("scratches, 1 in", prog(photo, lambda p: p.scuffs("scratches", count=10)), 0.5, 0.4, 1.0),
        ("pocket corner, 1 in", prog(photo, lambda p: p.wear(style="pocket", age=0.8)), 1.0, 1.0, 1.0),
    ]
    cells = [zoom(pr, cx, cy, w) for _, pr, cx, cy, w in cases]
    return grid(cells, [c[0] for c in cases], cols=4, cell=PX, title="close-ups at print density")


def layers_and_fields():
    @dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
    def erased(p, seed: int = 5):
        p.background("#efe6d2")
        art = p.layer("stamp")
        art.no_stroke()
        art.fill("#2c5f8a")
        art.rect(p.width * 0.12, p.height * 0.12, p.width * 0.76, p.height * 0.76, 18)
        art.fill("#efe6d2")
        art.text_size(p.width * 0.16)
        art.text_align("center", "center")
        art.text_font("display")
        art.text("POST", p.width * 0.5, p.height * 0.5)
        art.wear(style="pocket", age=1.0, erase=True)

    @dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
    def graded(p, seed: int = 5):
        card(p)
        p.fade(dd.ramp(like=p, angle="90deg") * 1.0)

    @dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
    def masked(p, seed: int = 6):
        photo(p)
        p.foxing(1.0, mask=dd.field_threshold(dd.ramp(like=p), level=0.5))

    @dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
    def stack(p, seed: int = 8):
        bleed(p)
        p.stains("coffee", center=(p.width * 0.3, p.height * 0.7))
        p.creases("half")
        p.edge_wear(chips=0.8, soil=0.6)
        p.fade(0.4)

    cells = [render(x) for x in (erased, graded, masked, stack)]
    labels = ["art layer worn with erase=True", "fade strength from a Field (top to bottom)",
              "foxing with mask= (right half)", "stains + creases + edge_wear + fade"]
    return grid(cells, labels, cols=4, cell=(PX, int(PX * 1.25)), title="layers, fields and masks")


def sheet():
    from PIL import Image

    sections = [ops(), styles(), closeups(), layers_and_fields()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks: every op runs on the standard scene.

TARGETS = {"scuffs": 60.0, "creases": 60.0, "stains": 60.0, "fade": 30.0, "foxing": 60.0, "sun_bleach": 30.0,
           "edge_wear": 100.0, "wear": 300.0}


@dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
def attic_photo(p, seed: int = 3):
    """A photo print from the attic."""
    photo(p)
    p.wear(style="attic", age=0.8)


@dd.program(size=(f"{W_IN}in", f"{H_IN}in"))
def pocket_card(p, seed: int = 3):
    """A card carried in a pocket."""
    bleed(p)
    p.wear(style="pocket", age=0.8)


PROGRAMS = {"attic_photo": attic_photo, "pocket_card": pocket_card}
