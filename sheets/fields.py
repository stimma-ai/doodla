"""Showcase sheet for the fields family: generators, field math, flows, contours,
structure helpers and measurement.

Lines are drawn with the family's own distance fields (exact, antialiased strokes);
filled polygons use Pillow at 3x until the vector family's fills are available here.
"""

import math

import numpy as np
from _common import dd, grid, inputs

TITLE = "fields"

#: Benchmark targets at 1024 x 1024 (ms) from the design contract.
TARGETS = {"noise": 15.0, "distance": 40.0, "facts": 30.0}


def _star(cx=500.0, cy=500.0, r1=380.0, r2=160.0, n=6):
    return [(cx + (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / n - math.pi / 2),
             cy + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / n - math.pi / 2)) for k in range(2 * n)]


#: Arguments for sweeps and benchmarks where the defaults are not enough.
ARGS = {
    "distance": {"source": inputs.shapes(1024, inputs.DOC), "signed": True},
    "contrast": {"region": (0, 0, 500, 1000), "against": (500, 0, 500, 1000)},
    "symmetry": {"group": "p6m", "cell": 120, "region": (0, 0, 1000, 1000)},
    "along_path": {"path": [(100, 100), (900, 100), (900, 900), (100, 900)]},
    "place": {"motif": [(0, 0), (10, 5), (0, 10)], "transforms": [[1, 0, 0, 1, 50, 50], [0, 1, -1, 0, 200, 200]]},
    "voronoi": {"points": [(100 + 97 * (k % 9), 100 + 89 * (k // 9)) for k in range(81)]},
    "delaunay": {"points": [(100 + 97 * (k % 9) + (k * 37) % 23, 100 + 89 * (k // 9)) for k in range(81)]},
    "colorize": {"colors": ["#10243e", "#3d6e8f", "#f2c14e", "#fff6e0"]},
    "field_curve": {"points": [(0, 0), (0.4, 0.15), (0.6, 0.85), (1, 1)]},
    "field_warp": {"flow": dd.curl_flow(scale=250, size=(1000, 1000), density=0.25)._handle, "distance": 40},
}

PAPER = np.array([0.957, 0.937, 0.902], np.float32)
INK = "#1d2433"
PALETTE = ["#1d2433", "#2e5e7e", "#e0a33a", "#c8553d", "#6b8f71", "#f4efe6"]


def hexrgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def board(px: int = 384, doc: float = 400.0, h: float | None = None):
    """An empty layer whose grid the fields fill: ``doc`` units across at ``px``."""
    return dd.Layer(doc, doc if h is None else h, density=px / doc)


def stroke(lines, width: float, like) -> np.ndarray:
    """Antialiased stroke coverage of polylines from their exact distance field."""
    if not len(lines):
        return np.zeros((like.height, like.width), np.float32)
    d = dd.distance(list(lines), like=like, closed=False)
    return ((d * -1 + width / 2) * like.density + 0.5).clamp(0, 1).numpy()


def fill_ink(polys, like) -> np.ndarray:
    """Antialiased fill coverage of closed polygons (even-odd) from a signed distance."""
    d = dd.distance(list(polys), like=like, signed=True, closed=True)
    return (d * -like.density + 0.5).clamp(0, 1).numpy()


def paint(like, *layers, paper=PAPER) -> np.ndarray:
    """Composites (coverage, color) pairs over paper."""
    rgb = np.broadcast_to(np.asarray(paper, np.float32), (like.height, like.width, 3)).copy()
    for cov, color in layers:
        a = np.asarray(cov, np.float32)[..., None]
        rgb = rgb * (1 - a) + hexrgb(color) * a
    return rgb


def polygons(like, items, ss: int = 3, outline=None, width: float = 1.0, paper=PAPER) -> np.ndarray:
    """Fills ``(points, color)`` polygons with Pillow at ``ss``x and downsamples."""
    from PIL import Image, ImageDraw

    w, h = like.width * ss, like.height * ss
    bg = tuple(int(v * 255 + 0.5) for v in paper)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    k = like.density * ss
    for pts, color in items:
        xy = [(float(x) * k, float(y) * k) for x, y in pts]
        if len(xy) >= 3:
            dr.polygon(xy, fill=color, outline=None)
    if outline is not None:
        for pts, _ in items:
            xy = [(float(x) * k, float(y) * k) for x, y in pts]
            if len(xy) >= 2:
                dr.line(xy + [xy[0]], fill=outline, width=max(1, round(width * k)), joint="curve")
    im = im.resize((like.width, like.height), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def circle(x, y, r, n=None):
    n = n or max(12, min(64, int(r * 2)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)


# ---------------------------------------------------------------------------
# Sections


def generators():
    g = board()
    photo = inputs.photo("pearl-earring", 384, 400.0)
    shapes = inputs.shapes(384, 400.0)
    cells = [
        ("noise fbm", dd.noise(scale=120, like=g, seed=3)),
        ("noise ridged", dd.noise(scale=160, style="ridged", like=g, seed=3)),
        ("noise billow", dd.noise(scale=120, style="billow", like=g, seed=3)),
        ("noise turbulence", dd.noise(scale=160, style="turbulence", like=g, seed=3)),
        ("noise warp=60", dd.noise(scale=140, warp=60, like=g, seed=4)),
        ("stretch=10 angle=30deg", dd.noise(scale=60, stretch=10, angle="30deg", octaves=7, like=g, seed=5)),
        ("noise simplex", dd.noise(scale=90, kind="simplex", like=g, seed=3)),
        ("noise value", dd.noise(scale=90, kind="value", like=g, seed=3)),
        ("noise cellular ridged", dd.noise(scale=120, kind="cellular", style="ridged", like=g, seed=3)),
        ("cells edge", dd.cells(scale=60, like=g, seed=2)),
        ("cells center", dd.cells(scale=60, measure="center", like=g, seed=2)),
        ("cells id", dd.cells(scale=60, measure="id", like=g, seed=2)),
        ("cells crackle", dd.cells(scale=45, measure="crackle", like=g, seed=2)),
        ("cells jitter=0.3", dd.cells(scale=50, jitter=0.3, like=g, seed=2)),
        ("ramp linear 30deg", dd.ramp(angle="30deg", like=g)),
        ("ramp radial", dd.ramp("radial", like=g)),
        ("ramp angular", dd.ramp("angular", like=g)),
        ("ramp square, mirror", dd.ramp("square", radius=60, repeat="mirror", like=g)),
        ("ramp diamond, repeat", dd.ramp("diamond", radius=80, repeat="repeat", like=g)),
        ("stripes 45deg", dd.pattern("stripes", spacing=24, angle="45deg", like=g)),
        ("dots", dd.pattern("dots", spacing=28, thickness=0.6, like=g)),
        ("grid", dd.pattern("grid", spacing=40, like=g)),
        ("checkers 15deg", dd.pattern("checkers", spacing=50, angle="15deg", like=g)),
        ("waves", dd.pattern("waves", spacing=22, thickness=0.35, amplitude=0.6, like=g)),
        ("rings, soft", dd.pattern("rings", spacing=26, softness=6, like=g)),
        ("spiral arms=3", dd.pattern("spiral", spacing=24, arms=3, like=g)),
        ("signed distance from a shape", dd.distance(shapes, signed=True).apply(
            lambda d: 0.5 + 0.5 * np.tanh(d / 30) * (0.82 + 0.18 * np.cos(d / 3.5))).colorize(
            ["#1d3557", "#457b9d", "#f1faee", "#e9c46a", "#e76f51"])),
        ("distance bands (star)", dd.distance(_star(200, 200, 160, 70), signed=True, closed=True, like=g)
         .apply(lambda d: 0.5 + 0.5 * np.cos(d / 7)) * dd.distance(_star(200, 200, 160, 70), like=g).smoothstep(0, 30)
         .invert().remap(0.25, 1, 0, 1)),
        ("field from image", photo.field("lightness")),
        ("field from function", dd.field_from_function(
            lambda x, y: 0.5 + 0.25 * (np.sin(np.hypot(x - 120, y - 150) / 9) + np.sin(np.hypot(x - 290, y - 230) / 9)),
            like=g)),
    ]
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=6, cell=300,
                title="Generators: noise, cells, ramps, patterns, distance, from images and functions")


def math_section():
    g = board()
    n = dd.noise(scale=120, like=g, seed=8)
    flow = dd.curl_flow(scale=200, like=g, seed=2)
    stripes = dd.pattern("stripes", spacing=18, like=g)
    pal = ["#10243e", "#2e5e7e", "#7fb3c4", "#f2e3c6", "#e0a33a", "#8c3b2a"]
    pairs = [
        ("noise", n, "levels 0.35..0.65", n.levels(black=0.35, white=0.65)),
        ("noise", n, "curve (S)", n.curve([(0, 0), (0.42, 0.1), (0.58, 0.9), (1, 1)])),
        ("noise", n, "threshold soft", n.threshold(0.5, softness=0.04)),
        ("noise", n, "terraces (apply floor)", n.normalize().apply(lambda a: np.floor(a * 7) / 6)),
        ("checkers", dd.pattern("checkers", spacing=40, like=g), "blur 6",
         dd.pattern("checkers", spacing=40, like=g).blur(6)),
        ("soft photo", inputs.photo("pearl-earring", 384, 400.0).field("lightness").blur(2.5), "sharpen",
         inputs.photo("pearl-earring", 384, 400.0).field("lightness").blur(2.5).sharpen(radius=3, amount=2.5)),
        ("stripes", stripes, "warp by curl flow", stripes.warp(flow, distance=35)),
        ("noise, 3 octaves", dd.noise(scale=150, octaves=3, like=g, seed=8), "slope",
         dd.noise(scale=150, octaves=3, like=g, seed=8).slope().normalize()),
        ("ramp x noise", dd.ramp(like=g) * n, "screen with rings",
         (dd.ramp(like=g) * n).combine(dd.pattern("rings", spacing=40, softness=10, like=g), mode="screen")),
        ("radial", dd.ramp("radial", like=g), "mix(noise, t=radial)", n.mix(dd.cells(scale=50, like=g), t=dd.ramp("radial", like=g))),
        ("warped ridged noise", dd.noise(scale=180, style="ridged", warp=70, like=g, seed=11),
         "colorize (OKLab ramp)", dd.noise(scale=180, style="ridged", warp=70, like=g, seed=11).colorize(pal)),
        ("cells id", dd.cells(scale=45, measure="id", like=g), "colorize, mixed with edges",
         dd.cells(scale=45, measure="id", like=g).colorize(pal[1:5]).numpy()[..., :3]
         * dd.cells(scale=45, like=g).smoothstep(0.0, 0.25).numpy()[..., None]),
    ]
    cells, labels = [], []
    for a_lab, a, b_lab, b in pairs:
        cells += [a, b]
        labels += [a_lab, "-> " + b_lab]
    return grid(cells, labels, cols=6, cell=300, title="Field math: before and after")


def flow_drawing():
    px, doc = 900, 600.0
    g = board(px, doc)
    flow = dd.curl_flow(scale=260, octaves=2, like=g, seed=21)
    flow = flow.add(dd.direction_flow(angle="-20deg", like=g), weight=0.35)
    spacing = dd.noise(scale=300, like=g, seed=5).remap(3.5, 11)
    lines = flow.streamlines(spacing=spacing, separation=0.55, min_length=20, region=(34, 34, 532, 532), seed=3)
    ink = stroke(lines, 1.3, g)
    frame = stroke([[(24, 24), (576, 24), (576, 576), (24, 576), (24, 24)]], 1.6, g)
    return paint(g, (ink, INK), (frame, INK)), f"flow field: {len(lines)} streamlines, spacing varies with noise"


def topo_drawing():
    px, doc = 900, 600.0
    g = board(px, doc)
    h = dd.noise(scale=420, octaves=4, warp=90, like=g, seed=7) * 0.8 + dd.noise(
        scale=260, octaves=3, style="ridged", like=g, seed=9) * 0.2
    h = h.normalize()
    levels = [i / 32 for i in range(1, 32)]
    cs = h.contours(levels, min_length=6)
    minor = [ln for c in cs for ln in c["lines"] if round(c["level"] * 32) % 4]
    major = [ln for c in cs for ln in c["lines"] if round(c["level"] * 32) % 4 == 0]
    tint = h.colorize(["#dfe7d8", "#efe6cf", "#e7d2b4", "#d8bfa6", "#f6f2ee"]).numpy()[..., :3]
    rgb = paint(g, (stroke(minor, 0.7, g), "#6d5a4a"), (stroke(major, 1.6, g), "#4a3528"), paper=PAPER)
    rgb = rgb * 0.55 + rgb * tint * 0.45
    return rgb, f"topographic: {len(minor) + len(major)} contour lines at 31 levels"


def leaf(size=1.0):
    """A leaf pointing along +x, fuller on one side."""
    u = np.linspace(0, 1, 24)
    top = np.stack([(u - 0.5) * size, -0.30 * size * np.sin(np.pi * u) ** 0.9], 1)
    bot = np.stack([(u[::-1] - 0.5) * size, 0.16 * size * np.sin(np.pi * u[::-1]) ** 1.2], 1)
    return np.vstack([top, bot[1:]])


def borders():
    out = []
    # Rectangle: leaves along the sides, rosettes on the corners, an inset rule.
    px, doc = 600, 400.0
    g = board(px, doc)
    rect = [(30, 30), (370, 30), (370, 370), (30, 370)]
    b = dd.along_path(rect, spacing=26)
    leaves = dd.place(leaf(20), b["edges"])
    ros = [circle(0, 0, 9)] + [np.array([(0, 0), (12 * math.cos(a), 12 * math.sin(a))]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    corners = dd.place(ros, b["corners"])
    rule = dd.along_path([(48, 48), (352, 48), (352, 352), (48, 352)], spacing=12)
    dots = [circle(t[4], t[5], 1.6, 10) for t in rule["edges"]]
    rgb = paint(g, (fill_ink(leaves, g), "#6b8f71"), (stroke(leaves, 0.8, g), INK),
                (stroke(corners, 1.4, g), "#c8553d"), (fill_ink(dots, g), "#2e5e7e"))
    out.append((rgb, "border: motif along a rectangle, corner motifs"))
    # Circle: aligned motifs around a closed curve (no corners), offset inward.
    g = board(px, doc)
    ring = circle(200, 200, 150, 180)
    b = dd.along_path(ring, spacing=22)
    chev = np.array([(-6, -7), (4, 0), (-6, 7)], np.float32)
    marks = dd.place(chev, b["edges"])
    b2 = dd.along_path(ring, spacing=44, offset=-22)
    leaves = dd.place(leaf(26), b2["edges"])
    rgb = paint(g, (stroke(marks, 1.6, g), INK), (fill_ink(leaves, g), "#e0a33a"),
                (stroke(leaves, 0.8, g), INK), (stroke([np.vstack([ring, ring[:1]])], 0.8, g), INK))
    out.append((rgb, "border: around a circle, two offsets"))
    # A hexagon with stretched links that meet exactly, corner diamonds.
    g = board(px, doc)
    hexa = [(200 + 165 * math.cos(a), 200 + 165 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
    b = dd.along_path(hexa, spacing=30, stretch=True)
    link = [np.array([(-15, -5), (15, -5), (15, 5), (-15, 5), (-15, -5)], np.float32)]
    links = dd.place(link, b["edges"])
    dia = [np.array([(0, -11), (11, 0), (0, 11), (-11, 0)], np.float32)]
    corners = dd.place(dia, b["corners"])
    rgb = paint(g, (stroke(links, 1.4, g), INK), (fill_ink(corners, g), "#c8553d"))
    out.append((rgb, "border: stretched links on a hexagon"))
    return out


def motif(a: float):
    """An asymmetric, filled motif (no mirror or turn maps it to itself), about 0.4a."""
    pts = np.array([(0.05, 0.08), (0.55, 0.02), (0.92, 0.22), (0.62, 0.30), (0.80, 0.58), (0.42, 0.46),
                    (0.26, 0.86), (0.14, 0.42)])
    return pts * 0.40 * a + np.array([0.06, 0.05]) * a


def symmetry_section():
    cells, labels = [], []
    px, doc = 300, 300.0
    g = board(px, doc)
    groups = ["rotate", "mirror", "kaleidoscope", "p1_frieze", "p11g", "p1m1", "p2_frieze", "p2mg", "p11m", "p2mm",
              "p1", "p2", "pm", "pg", "cm", "pmm", "pmg", "pgg", "cmm", "p4", "p4m", "p4g", "p3", "p3m1", "p31m",
              "p6", "p6m"]
    for gname in groups:
        if gname in ("rotate", "mirror", "kaleidoscope"):
            a = 300
            m = motif(a) * 0.75 + np.array([10, -120])
            ts = dd.symmetry(gname, n=7 if gname == "rotate" else 6, x=150, y=150)
        elif gname in ("p1_frieze", "p11g", "p1m1", "p2_frieze", "p2mg", "p11m", "p2mm"):
            a = 100
            m = motif(a) * 1.1 + np.array([0.0, 2.0])
            ts = dd.symmetry(gname, cell=a, x=0, y=150, region=(0, 0, 300, 300))
        else:
            hexa = gname in ("p3", "p3m1", "p31m", "p6", "p6m")
            a = 110 if hexa else 100
            m = motif(a) * (0.8 if gname in ("p6m", "p4m", "p4g", "cmm", "p3m1", "p31m", "p6") else 1.0)
            ts = dd.symmetry(gname, cell=a, x=0, y=0, region=(0, 0, 300, 300), ratio=1.2 if gname in
                             ("pm", "pg", "pmm", "pmg", "pgg", "cm", "cmm", "p1", "p2") else 1.0)
        items = []
        for t in ts:
            pts = m @ np.array([[t[0], t[1]], [t[2], t[3]]]) + np.array([t[4], t[5]])
            det = t[0] * t[3] - t[1] * t[2]
            items.append((pts, "#2e5e7e" if det > 0 else "#e0a33a"))
        cells.append(polygons(g, items, outline="#1d2433", width=0.8))
        labels.append(gname)
    return grid(cells, labels, cols=9, cell=240,
                title="Symmetry: 3 rosettes, 7 frieze groups, 17 wallpaper groups (blue: turned copies, gold: mirrored)")


def scatter_section():
    cells, labels = [], []
    g = board(384, 400.0)
    photo = inputs.photo("pearl-earring", 384, 400.0)
    for kind in ["poisson", "jitter", "hex", "sunflower"]:
        pts = dd.scatter(kind, spacing=14, like=g, seed=4)
        dots = [circle(x, y, r * 0.55, 12) for x, y, r in pts]
        cells.append(paint(g, (fill_ink(dots, g), INK)))
        labels.append(f"scatter {kind} ({len(pts)})")
    # Stippling: Poisson disk with density from the photo's darkness.
    dens = photo.field("lightness").invert().levels(black=0.3, white=0.95, gamma=0.9)
    pts = dd.scatter(spacing=2.6, density=dens, seed=2)
    dots = [circle(x, y, 1.05, 8) for x, y, r in pts]
    cells.append(paint(g, (fill_ink(dots, g), "#141414")))
    labels.append(f"poisson stipple, density from a photo ({len(pts)})")
    # Packing: plain, field-driven, inside a shape.
    pal = ["#2e5e7e", "#e0a33a", "#c8553d", "#6b8f71", "#7fb3c4"]
    c = dd.pack_circles(min_radius=2, max_radius=40, padding=1.5, like=g, seed=3)
    cells.append(polygons(g, [(circle(x, y, r), pal[i % 5]) for i, (x, y, r) in enumerate(c)]))
    labels.append(f"pack_circles ({len(c)})")
    size = dd.ramp("radial", like=g).invert()
    c = dd.pack_circles(min_radius=2, max_radius=26, size=size, padding=1, like=g, seed=3)
    cells.append(polygons(g, [(circle(x, y, r), pal[int(r) % 5]) for x, y, r in c], outline="#1d2433", width=0.6))
    labels.append("pack_circles, size from a radial field")
    shape = dd.distance(_star(200, 200, 185, 85), signed=True, closed=True, like=g).threshold(0, softness=0.01).invert()
    c = dd.pack_circles(min_radius=1.5, max_radius=22, mask=shape, padding=1, like=g, seed=5)
    cells.append(polygons(g, [(circle(x, y, r), pal[(i * 7) % 5]) for i, (x, y, r) in enumerate(c)]))
    labels.append("pack_circles inside a mask")
    # Voronoi: raw and relaxed, as stained glass; Delaunay low-poly.
    pts = dd.scatter("random", spacing=34, like=g, seed=8)
    raw = dd.voronoi(pts, like=g)
    cells.append(polygons(g, [(c, PALETTE[1 + i % 4]) for i, c in enumerate(raw)], outline="#1d2433", width=2.0))
    labels.append("voronoi (random points)")
    rel = dd.voronoi(dd.scatter(spacing=11, like=g, seed=8), like=g, relax=3)
    pf = photo.numpy()
    items = []
    for c in rel:
        cx, cy = c.mean(0)
        col = pf[min(383, int(cy * 0.96)), min(383, int(cx * 0.96)), :3]
        items.append((c, "#%02x%02x%02x" % tuple(int(v * 255) for v in col)))
    cells.append(polygons(g, items, outline="#1d2433", width=0.6))
    labels.append(f"voronoi relax=3, colored from a photo ({len(rel)})")
    pts = dd.scatter(spacing=16, density=photo.field("lightness").slope().normalize().levels(0, 0.4) + 0.08, seed=1)
    corners = [(0, 0), (400, 0), (400, 400), (0, 400)]
    tris = dd.delaunay(np.vstack([pts[:, :2], corners]))
    items = []
    for t in tris:
        cx, cy = t.mean(0)
        col = pf[min(383, int(cy * 0.96)), min(383, int(cx * 0.96)), :3]
        items.append((t, "#%02x%02x%02x" % tuple(int(v * 255) for v in col)))
    cells.append(polygons(g, items))
    labels.append(f"delaunay low-poly ({len(tris)} triangles)")
    return grid(cells, labels, cols=6, cell=300, title="Scatter, packing, Voronoi and Delaunay")


def tiles_section():
    cells, labels = [], []
    g = board(256, 256.0)
    pal = ["#0f2a3a", "#1f6f78", "#f4d58d", "#bf4342"]
    a = dd.noise(scale=64, warp=40, style="ridged", tile=True, like=g, seed=3)
    b = dd.cells(scale=40, measure="crackle", tile=True, like=g, seed=6)
    tile = a.colorize(pal).numpy()
    tile[..., :3] *= b.numpy()[..., None] * 0.8 + 0.2
    for arr, lab in [(tile, "tile=True")]:
        mosaic = np.tile(arr[..., :3], (2, 2, 1))
        cells.append(mosaic)
        layer = dd.Layer.from_numpy(np.ascontiguousarray(arr))
        labels.append(f"{lab}: 2 x 2, seam_error {layer.seam_error():.2f}")
    plain = dd.noise(scale=64, warp=40, style="ridged", like=g, seed=3)
    cells.append(np.tile(plain.colorize(pal).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"without tile: seam_error {plain.seam_error():.2f}")
    fixed = plain.seamless(overlap=0.3)
    cells.append(np.tile(fixed.colorize(pal).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"field_seamless: seam_error {fixed.seam_error():.2f}")
    simp = dd.noise(scale=40, kind="simplex", tile=True, like=g, seed=9)
    cells.append(np.tile(simp.colorize(["#20123a", "#a23b72", "#f18f01", "#fff1d0"]).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"simplex tile=True: seam_error {simp.seam_error():.2f}")
    return grid(cells, labels, cols=4, cell=300, title="Seamless tiles, each shown 2 x 2")


def facts_section():
    from PIL import Image, ImageDraw

    cells, labels = [], []
    for name in ["pearl-earring", "blue-marble"]:
        ph = inputs.photo(name, 384, 400.0)
        f = ph.facts(colors=6)
        im = Image.fromarray((np.clip(ph.numpy()[..., :3], 0, 1) * 255).astype(np.uint8))
        bar = Image.new("RGB", (384, 48), (244, 242, 238))
        dr = ImageDraw.Draw(bar)
        x = 0
        for d in f["dominant_colors"]:
            w = max(1, round(d["share"] * 384))
            dr.rectangle([x, 0, x + w, 48], fill=d["color"])
            x += w
        out = Image.new("RGB", (384, 432), (244, 242, 238))
        out.paste(im, (0, 0))
        out.paste(bar, (0, 384))
        cells.append(out)
        labels.append(f"{name}: dominant colors (OKLab)")
    # Ink box and the largest clear rectangle of a drawn layer.
    g = board(384, 400.0)
    cov = fill_ink([_star(150, 230, 110, 50, 5), circle(330, 90, 40)], g)
    rgba = np.zeros((g.height, g.width, 4), np.float32)
    rgba[..., :3] = hexrgb("#c8553d")
    rgba[..., 3] = cov
    layer = dd.Layer.from_numpy(rgba, density=g.density)
    f = layer.facts()
    k = g.density
    rgb = paint(g, (cov, "#c8553d"))
    im = Image.fromarray((rgb * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    x, y, w, h = f["ink_box"]
    dr.rectangle([x * k, y * k, (x + w) * k - 1, (y + h) * k - 1], outline=(29, 36, 51), width=2)
    x, y, w, h = f["clear_rect"]
    dr.rectangle([x * k + 3, y * k + 3, (x + w) * k - 4, (y + h) * k - 4], outline=(46, 94, 126), width=3)
    cells.append(im)
    labels.append(f"ink box (dark), clear rect (blue), coverage {f['coverage']:.2f}")
    # Contrast of text-like marks against two backgrounds.
    for bgc, name in [("#f4efe6", "on paper"), ("#7a8a99", "on slate")]:
        back = dd.Layer.from_numpy(np.dstack([np.broadcast_to(hexrgb(bgc), (g.height, g.width, 3)),
                                              np.ones((g.height, g.width))]).astype(np.float32), density=k)
        marks = stroke([np.array([(60, 120 + 40 * i), (340, 120 + 40 * i)]) for i in range(5)], 10, g)
        ink = np.zeros((g.height, g.width, 4), np.float32)
        ink[..., :3] = hexrgb("#1d2433")
        ink[..., 3] = marks
        r = dd.Layer.from_numpy(ink, density=k).contrast(behind=back)
        cells.append(paint(g, (marks, "#1d2433"), paper=hexrgb(bgc)))
        labels.append(f"contrast {name}: {r['ratio']:.1f} ({r['passes']})")
    return grid(cells, labels, cols=5, cell=300, title="Measurement: facts and contrast")


def sheet():
    from PIL import Image

    flow_rgb, flow_lab = flow_drawing()
    topo_rgb, topo_lab = topo_drawing()
    border_cells = borders()
    drawings = grid([flow_rgb, topo_rgb], [flow_lab, topo_lab], cols=2, cell=900,
                    title="Drawings from flows and contours")
    border_sheet = grid([c for c, _ in border_cells], [lab for _, lab in border_cells], cols=3, cell=600,
                        title="Borders: motifs along paths, with corners")
    parts = [generators(), math_section(), drawings, border_sheet, symmetry_section(), scatter_section(),
             tiles_section(), facts_section()]
    w = max(p.width for p in parts)
    h = sum(p.height for p in parts)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for p in parts:
        out.paste(p, ((w - p.width) // 2, y))
        y += p.height
    return out
