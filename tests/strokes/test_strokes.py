import inspect

import numpy as np
import pytest

import doodla as dd

STROKE_OPS = ["pen", "brush", "pencil", "charcoal", "pastel", "crayon", "marker", "highlighter", "airbrush", "watercolor"]


def wave(n=64, x0=10, x1=150, y=40, amp=12):
    x = np.linspace(x0, x1, n)
    return np.stack([x, y + amp * np.sin((x - x0) / (x1 - x0) * 2 * np.pi)], 1)


def paper(w=160, h=80, bg="white", density=1):
    return dd.Layer(w, h, density=density, background=bg)


def darkness(layer):
    return float((1 - layer.numpy()[..., :3]).sum())


@pytest.mark.parametrize("op", STROKE_OPS)
def test_each_medium_marks_paper_and_returns_the_layer(op):
    layer = paper()
    out = getattr(layer, op)(wave(), tip_width=6)
    assert out is layer
    assert darkness(layer) > 40
    assert np.isfinite(layer.numpy()).all()


def test_pastel_shows_on_dark_paper():
    layer = paper(bg="#202830")
    before = layer.numpy()[..., 0].sum()
    layer.pastel(wave(), tip_width=8)
    assert layer.numpy()[..., 0].sum() > before + 100


def test_pressure_widens_a_pointed_pen():
    light, heavy = paper(), paper()
    light.pen(wave(), tip_width=8, pressure=0.2, profile="even")
    heavy.pen(wave(), tip_width=8, pressure=1.0, profile="even")
    assert darkness(heavy) > darkness(light) * 1.8


def test_pressure_column_and_batches():
    pts = np.column_stack([wave(), np.linspace(0.1, 1.0, 64)])
    layer = paper()
    layer.pen(pts, tip_width=8)
    px = layer.numpy()
    # Thin at the light start, wide at the heavy end.
    col = lambda x: (px[:, x, 0] < 0.5).sum()
    assert col(150) > col(14)
    batch = paper()
    batch.marker([wave(y=20, amp=4), wave(y=60, amp=4)])
    assert darkness(batch) > 2 * darkness(paper().marker(wave(y=20, amp=4))) * 0.9


def test_marker_overlap_darkens_and_watercolor_merges_when_wet_together():
    a = paper()
    a.marker(np.array([[20, 40], [140, 40]]), tip_width=10)
    once = a.numpy()[40, 80, 0]
    a.marker(np.array([[80, 10], [80, 70]]), tip_width=10)
    assert a.numpy()[40, 80, 0] < once - 0.05
    # Two strokes in one call are wet together: no extra darkening where they cross.
    together = paper()
    together.watercolor([np.array([[20, 40], [140, 40]]), np.array([[80, 10], [80, 70]])], tip_width=14, granulation=0)
    apart = paper()
    apart.watercolor(np.array([[20, 40], [140, 40]]), tip_width=14, granulation=0)
    apart.watercolor(np.array([[80, 10], [80, 70]]), tip_width=14, granulation=0)
    assert together.numpy()[40, 80, 0] > apart.numpy()[40, 80, 0] + 0.05


def test_deterministic_and_seeded():
    def draw(seed):
        layer = paper()
        layer.brush(wave(), tip_width=12, load=0.4, seed=seed)
        return layer.numpy()

    assert np.array_equal(draw(3), draw(3))
    assert not np.array_equal(draw(3), draw(4))


def test_preview_matches_final():
    """A low-density render looks like a downsampled high-density one."""
    lo, hi = paper(density=1), paper(density=4)
    for layer in (lo, hi):
        layer.pencil(wave(), tip_width=3, side=0.5)
        layer.watercolor(wave(y=50, amp=6), tip_width=12)
    h = hi.numpy()[..., :3].reshape(80, 4, 160, 4, 3).mean(axis=(1, 3))
    l = lo.numpy()[..., :3]
    assert abs(h.mean() - l.mean()) < 0.01
    assert np.abs(h - l).mean() < 0.04


def test_fills():
    square = np.array([[20, 10], [140, 10], [140, 70], [20, 70]], float)
    for style in ["hatch", "crosshatch", "scribble", "stipple"]:
        layer = paper()
        layer.hatch(square, style=style, medium="pen")
        assert darkness(layer) > 100, style
        inside = layer.numpy()[12:68, 22:138, 0]
        outside = layer.numpy()[:4, :, 0]
        assert inside.mean() < outside.mean()
    lines = dd.hatch_lines(square, spacing=5)
    assert isinstance(lines, list) and lines[0].shape[1] == 3
    graded = paper()
    graded.wash(square, grade=0.9)
    px = graded.numpy()
    assert px[20, 80, 0] < px[62, 80, 0]


def test_smudge_and_erase():
    layer = paper()
    layer.charcoal(np.array([[20, 40], [140, 40]]), tip_width=10)
    before = layer.numpy().copy()
    layer.smudge(np.array([[80, 40], [80, 75]]), tip_width=10)
    assert layer.numpy()[60, 80, 0] < before[60, 80, 0]
    layer.erase(np.array([[30, 40], [60, 40]]), tip_width=14, ground="white")
    assert layer.numpy()[40, 45, 0] > before[40, 45, 0] + 0.3


def test_errors_are_helpful():
    layer = paper()
    with pytest.raises(TypeError, match="Did you mean 'pressure'"):
        layer.pen(wave(), presure=0.5)
    with pytest.raises(ValueError, match="nib must be one of"):
        layer.pen(wave(), nib="round")
    with pytest.raises(TypeError, match="points"):
        layer.pencil("not points")
    sig = inspect.signature(dd.Layer.watercolor)
    assert list(sig.parameters)[:3] == ["self", "points", "color"]


def test_letter_outlines_as_paths_and_shapes():
    c = dd.Canvas(200, 100)
    outlines = c.text_paths("Ab", 20, 80, font_size=70)
    layer = paper(200, 100)
    layer.pen(outlines, nib="broad", tip_width=3)
    assert darkness(layer) > 200
    filled = paper(200, 100)
    filled.wash(outlines, color="#c0302a")
    assert darkness(filled) > 1000


def test_paper_sheet_drives_media():
    pts = np.array([[20, 40], [180, 40]], float)
    change = {}
    for stock in ("rough", "hot_press"):
        layer = paper(200, 80, density=3)
        layer.paper(stock=stock)
        sheet = dd.paper_sheet(stock=stock, like=layer)
        before = layer.numpy()[..., 0].copy()
        layer.pencil(pts, side=1.0, tip_width=4, pressure=0.6, paper=sheet)
        change[stock] = layer.numpy()[..., 0] - before
    # Rough paper leaves more of the sheet showing through than smooth paper.
    gaps = {k: float((d[100:140, 90:510] > -0.02).mean()) for k, d in change.items()}
    assert gaps["rough"] > gaps["hot_press"]
    with pytest.raises(TypeError, match="paper expects a stock name or the dict"):
        paper().pencil(pts, paper=3)


def test_svg_and_dd_path_inputs():
    svg_curve = "M 15 40 C 55 5 105 75 145 40"
    p_curve = dd.Path(svg_curve)
    # Single SVG string and dd.Path match closely for strokes.
    a, b = paper(), paper()
    a.pen(svg_curve, tip_width=5, profile="script")
    b.pen(p_curve, tip_width=5, profile="script")
    assert darkness(a) > 80
    assert np.allclose(a.numpy(), b.numpy(), atol=1e-4)

    # Lists of dd.Path and SVG strings work for stroke ops, smudge, and erase.
    batch = paper()
    p1, p2 = dd.Path("M 15 25 L 145 25"), dd.Path("M 15 55 L 145 55")
    batch.charcoal([p1, p2], tip_width=8)
    before = batch.numpy().copy()
    batch.smudge(dd.Path("M 80 20 L 80 65"), tip_width=12)
    assert batch.numpy()[40, 80, 0] < before[40, 80, 0]
    batch.erase(dd.Path("M 25 25 L 60 25"), tip_width=14, ground="white")
    assert batch.numpy()[25, 42, 0] > before[25, 42, 0] + 0.3

    # Closed shapes via dd.Path and SVG strings work for wash, hatch, and hatch_lines.
    box_path = dd.Path.rect(20, 12, 120, 56)
    box_svg = "M 20 12 L 140 12 L 140 68 L 20 68 Z"
    w_path, w_svg = paper(), paper()
    w_path.wash(box_path, color="#2f6aa3")
    w_svg.wash(box_svg, color="#2f6aa3")
    assert darkness(w_path) > 500
    assert np.allclose(w_path.numpy(), w_svg.numpy(), atol=1e-4)

    h_path = paper()
    h_path.hatch(box_path, style="crosshatch", medium="pen")
    assert darkness(h_path) > 100
    lines_p = dd.hatch_lines(box_path, spacing=6)
    lines_s = dd.hatch_lines(box_svg, spacing=6)
    lines_c = dd.hatchLines(box_path, spacing=6)
    assert len(lines_p) > 4 and len(lines_p) == len(lines_s) == len(lines_c)


def test_direction_aware_pressure_and_broad_nib():
    down_pts = np.array([[80.0, 10.0], [80.0, 70.0]])
    up_pts = np.array([[80.0, 70.0], [80.0, 10.0]])
    for kw in ({"profile": "direction"}, {"pressure": "direction"}, {"profile": "script"}):
        d, u = paper(), paper()
        d.pen(down_pts, tip_width=10, flex=0.9, **kw)
        u.pen(up_pts, tip_width=10, flex=0.9, **kw)
        assert darkness(d) > darkness(u) * 2.5, kw

    # Broad nib at angle=0 (horizontal chisel): vertical stroke is wide, horizontal is thin.
    vert, horiz = paper(), paper()
    vert.pen(np.array([[80.0, 15.0], [80.0, 65.0]]), nib="broad", angle=0.0, tip_width=12, profile="even")
    horiz.pen(np.array([[55.0, 40.0], [105.0, 40.0]]), nib="broad", angle=0.0, tip_width=12, profile="even")
    assert darkness(vert) > darkness(horiz) * 2.5


def test_per_pixel_absorbency_field():
    w, h = 160, 80
    flat = dd.Field(np.full((h, w), 0.5, dtype=np.float32))
    ab_arr = np.zeros((h, w), dtype=np.float32)
    ab_arr[:, w // 2:] = 1.0
    sheet = {"tooth": flat, "relative_height": flat, "absorbency": dd.Field(ab_arr)}

    # Pen and sumi brush both wick and bleed further on the absorbent right half. Wicking
    # is a physical length, so look at about 100 pixels per inch.
    # Compared with the same stroke on paper that drinks nothing.
    d = 6
    dry = {**sheet, "absorbency": dd.Field(np.zeros((h, w), dtype=np.float32))}
    line = np.array([[10.0, 40.0], [150.0, 40.0]])

    def halves(op, kw, sheet=None, **extra):
        layer = paper(w, h, density=d)
        getattr(layer, op)(line, **({"paper": sheet} if sheet else {}), **kw, **extra)
        img = 1.0 - layer.numpy()[..., 0]
        return float(img[:, 20 * d:65 * d].sum()), float(img[:, 95 * d:140 * d].sum())

    for op, kw in (("pen", {"tip_width": 3.0, "profile": "even"}), ("brush", {"tip_width": 10.0, "profile": "even", "water": 0.3})):
        (l0, r0), (l1, r1) = halves(op, kw, dry), halves(op, kw, sheet)
        assert r1 > r0 * 1.03 and abs(l1 - l0) < 0.01 * l0, (op, l0, r0, l1, r1)
    # The same Field passed as absorbency= varies it too.
    (l0, r0) = halves("pen", {"tip_width": 3.0, "profile": "even"}, absorbency=0.0)
    (l1, r1) = halves("pen", {"tip_width": 3.0, "profile": "even"}, absorbency=dd.Field(ab_arr))
    assert r1 > r0 * 1.03 and abs(l1 - l0) < 0.01 * l0, (l0, r0, l1, r1)

    # Wash also responds spatially to the absorbency Field.
    w_layer = paper(w, h)
    w_layer.wash(np.array([[10.0, 10.0], [150.0, 10.0], [150.0, 70.0], [10.0, 70.0]]), color="#2f6aa3", paper=sheet)
    w_img = 1.0 - w_layer.numpy()[..., 0]
    assert abs(float(w_img[25:55, 25:65].mean()) - float(w_img[25:55, 95:135].mean())) > 0.02


def test_light_pencil_continuous_at_high_density():
    layer = paper(160, 40, density=4)
    layer.pencil(np.array([[15.0, 20.0], [145.0, 20.0]]), tip_width=2.0, pressure=0.25, profile="even")
    img = layer.numpy()[..., 0]
    # Every pixel column across the interior of the stroke should carry a mark (no dotted breakup).
    col_min = img[:, 100:540].min(axis=0)
    assert float((col_min < 0.94).mean()) > 0.98


def test_smudge_is_smooth_without_banding():
    layer = paper(160, 60, density=2)
    # Crisp vertical charcoal bar at x=40.
    layer.charcoal(np.array([[40.0, 10.0], [40.0, 50.0]]), tip_width=10, pressure=0.95)
    # Drag finger horizontally across the bar into clean white paper.
    layer.smudge(np.array([[36.0, 30.0], [135.0, 30.0]]), tip_width=18, strength=0.8)
    row = 1.0 - layer.numpy()[56:64, 96:240, 0].mean(axis=0)
    # Smudge carried pigment smoothly into the clean region with tiny step-to-step oscillation.
    assert row[0] > 0.15 and row[0] > row[-1]
    diffs = np.diff(row)
    assert float(np.abs(diffs).max()) < 0.06


@pytest.mark.parametrize(
    "op,kw",
    [
        ("charcoal", {"tip_width": 10, "pressure": 0.65}),
        ("pastel", {"tip_width": 10, "color": "#c8553d"}),
        ("pencil", {"tip_width": 3, "side": 0.8, "pressure": 0.65}),
        ("brush", {"tip_width": 14, "load": 0.8}),
        ("brush", {"tip_width": 14, "paint": "gouache", "color": "#d4552b"}),
        ("watercolor", {"tip_width": 16, "color": "#2f6aa3"}),
        ("pen", {"tip_width": 6, "profile": "direction"}),
        ("pen", {"tip_width": 8, "nib": "broad"}),
    ],
)
def test_preview_fidelity_across_media(op, kw):
    lo, hi = paper(density=1), paper(density=4)
    for layer in (lo, hi):
        getattr(layer, op)(wave(), **kw)
    h = hi.numpy()[..., :3].reshape(80, 4, 160, 4, 3).mean(axis=(1, 3))
    l = lo.numpy()[..., :3]
    assert abs(h.mean() - l.mean()) < 0.015, op
    assert np.abs(h - l).mean() < 0.045, op


def test_thread_count_determinism():
    import os
    import subprocess
    import sys

    code = (
        "import hashlib, numpy as np, doodla as dd;"
        "l = dd.Layer(120, 80, density=2, background='white');"
        "pts = np.stack([np.linspace(10, 110, 40), 40 + 12*np.sin(np.linspace(0, 6.28, 40))], 1);"
        "l.wash([[10, 10], [110, 10], [110, 70], [10, 70]], color='#2f6aa3', seed=1);"
        "l.charcoal(pts, tip_width=8, seed=2);"
        "l.pastel(pts + [0, 8], tip_width=7, color='#c8553d', seed=3);"
        "l.brush(pts - [0, 8], tip_width=10, seed=4);"
        "l.brush(pts, tip_width=9, paint='gouache', color='#e8c547', seed=5);"
        "l.pen(pts, tip_width=4, profile='direction', seed=6);"
        "l.smudge([[20, 40], [100, 40]], tip_width=14, seed=7);"
        "print(hashlib.sha256(l.numpy().tobytes()).hexdigest())"
    )
    digests = []
    for n in ("1", "4"):
        env = {**os.environ, "RAYON_NUM_THREADS": n}
        out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
        digests.append(out)
    assert digests[0] == digests[1]



# ---------------------------------------------------------------------------
# A thin stroke previews as it prints: a low-density render matches the high-density
# one averaged down, for every medium. Ink that covers part of a pixel must filter
# light like the average of the covered and clear parts.

THIN = [
    ("pen", {"nib": "pointed"}, 0.4),
    ("pen", {"nib": "fine"}, 0.4),
    ("pen", {"nib": "brush"}, 0.4),
    ("pen", {"nib": "broad"}, 0.4),
    ("marker", {}, 0.4),
    ("marker", {"tip": "chisel"}, 0.6),
    ("highlighter", {"color": "#3a9fff"}, 0.6),
    ("pencil", {}, 1.0),
    ("pencil", {"side": 1.0}, 1.0),
    ("brush", {}, 1.0),
    ("brush", {"paint": "gouache", "color": "#d4552b"}, 1.0),
    ("airbrush", {}, 1.0),
    ("charcoal", {}, 2.0),
    ("pastel", {"color": "#c8553d"}, 2.0),
    ("crayon", {}, 2.0),
    ("watercolor", {}, 2.0),
]


def thin_render(op, kw, size, d):
    layer = dd.Layer(96, 40, density=d, background="white")
    pts = np.stack([np.linspace(8, 88, 30), 20 + 6 * np.sin(np.linspace(0, 3, 30))], 1)
    getattr(layer, op)(pts, tip_width=size, seed=3, **kw)
    a = layer.numpy()[..., :3].astype(np.float64)
    return a.reshape(40, d, 96, d, 3).mean(axis=(1, 3))


@pytest.mark.parametrize("op,kw,size", THIN, ids=[f"{op}-{'-'.join(map(str, kw.values())) or 'default'}" for op, kw, _ in THIN])
def test_thin_strokes_preview_like_the_final(op, kw, size):
    lo, hi = thin_render(op, kw, size, 1), thin_render(op, kw, size, 8)
    ink_lo, ink_hi = float((1 - lo).sum()), float((1 - hi).sum())
    assert 0.85 < ink_lo / ink_hi < 1.15, (ink_lo, ink_hi)


def test_ink_hairline_is_as_light_in_preview_as_in_print():
    def row(d):
        layer = dd.Layer(32, 32, density=d, background="white")
        layer.pen([(4, 16), (28, 16)], tip_width=0.5, nib="fine", color="black", absorbency=0, pool=0, load=1,
                  speed=0, pressure=1, profile="even")
        a = layer.numpy()[..., 0]
        return a.reshape(32, d, 32, d).mean(axis=(1, 3))[15:17, 16]

    assert np.allclose(row(1), row(16), atol=0.02), (row(1), row(16))


# ---------------------------------------------------------------------------
# Bad and runaway inputs fail fast with a clear message instead of corrupting the
# layer, panicking, or exhausting memory.


def test_non_finite_and_malformed_points_are_rejected():
    layer = paper(32, 32)
    with pytest.raises(ValueError, match="finite"):
        layer.airbrush([(4.5, 16.5, 1, 0, float("nan")), (27.5, 16.5, 1, 0, float("nan"))], tip_width=8)
    with pytest.raises(ValueError, match="finite"):
        layer.pen([(4, 16), (28, 16)], pressure=[0.5, float("inf")])
    with pytest.raises(ValueError, match="2 to 5 numbers"):
        layer.pen(np.empty((2, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="one value per point"):
        layer.pen([(4, 16), (28, 16)], pressure=np.array([], dtype=np.float32))
    with pytest.raises(ValueError, match="one value per point"):
        layer.pen([(4, 16), (28, 16)], pressure=[0.2])
    assert np.isfinite(layer.numpy()).all()


def test_runaway_geometry_is_bounded():
    layer = paper(64, 64)
    square = [(2, 2), (62, 2), (62, 62), (2, 62)]
    with pytest.raises(ValueError, match="spacing"):
        layer.hatch(square, spacing=0)
    with pytest.raises(ValueError, match="exceeds the limit"):
        dd.hatch_lines([(0, 0), (1000, 0), (1000, 1000), (0, 1000)], spacing=1e-3, style="crosshatch")
    # The generated sweep steps spacing over useful values, never zero.
    from doodla.sheets import spec, sweep_range

    for op in ("hatch", "hatch_lines"):
        spacing = next(p for p in spec(op)["params"] if p["name"] == "spacing")
        assert sweep_range(spacing)[0] > 0
    # A path far off the canvas costs nothing; one crossing it draws only what shows.
    off = paper(32, 32)
    off.pen([(-1e10, -100), (1e10, -100)], tip_width=1)
    assert off.numpy()[..., 0].min() == 1.0
    across = paper(32, 32)
    across.pen([(-1e10, 16.5), (1e10, 16.5)], tip_width=2, profile="even")
    assert across.numpy()[16, :, 0].max() < 0.5
    across.smudge([(-1e10, 16), (1e10, 16)], tip_width=4)
    # A huge smudge tip on a small layer works on the layer only.
    big = paper(32, 32)
    big.pencil([(2, 16), (30, 16)], tip_width=8)
    big.smudge([(2, 16), (30, 16)], tip_width=1_000_000, profile="even", pressure=1)
    assert np.isfinite(big.numpy()).all()
    # Many long strokes in one call are drawn in bounded batches.
    many = paper(256, 256)
    many.pen([np.array([(0, 0), (255, 255)], float)] * 200, tip_width=2)
    assert many.numpy()[128, 128, 0] < 0.2


def test_empty_tooth_field_and_zero_width():
    layer = paper(24, 24)
    layer.pencil([(4, 12), (20, 12)], tooth=dd.Field(np.zeros((0, 0), np.float32)))
    assert darkness(layer) > 1
    blank = paper(32, 32)
    blank.highlighter([(4.5, 16.5), (27.5, 16.5)], tip_width=0, profile="even")
    blank.pen([(4.5, 16.5), (27.5, 16.5)], tip_width=0)
    assert darkness(blank) == 0


def test_wash_continues_past_the_layer_edge():
    # A wash larger than the layer has no dried edge where the layer happens to end.
    def at(h, **kw):
        layer = dd.Layer(64, h, density=1, background="white")
        layer.wash([(-20, -20), (84, -20), (84, 84), (-20, 84)], water=1, edge=1, granulation=0, seed=1, **kw)
        return float(layer.numpy()[31, 32, 0])

    assert abs(at(32) - at(64)) < 0.02
    assert abs(at(32, paper_wetness=1) - at(64, paper_wetness=1)) < 0.02


def test_end_pressure_is_exact_on_a_short_last_segment():
    def alpha(pts):
        layer = dd.Layer(32, 32, density=1)
        layer.airbrush(pts, tip_width=18, flow=0.7, profile="even", speed=0, spray=0)
        return float(layer.numpy()[16, 13, 3])

    assert abs(alpha([(12.5, 16.5, 0.2), (13.5, 16.5, 1)]) - alpha([(13.5, 16.5, 1), (12.5, 16.5, 0.2)])) < 0.01


def test_scribble_keeps_separate_shapes_apart_and_stipple_fills_to_the_bottom():
    two = [[(10, 4), (30, 4), (30, 10), (10, 10)], [(40, 10.4), (60, 10.4), (60, 18), (40, 18)]]
    for line in dd.hatch_lines(two, style="scribble", angle=0, spacing=6, jitter=0, seed=1):
        assert line[:, 0].max() < 35 or line[:, 0].min() > 35
    dots = dd.hatch_lines([(0, 0), (100, 0), (100, 100), (0, 100)], style="stipple", spacing=5, jitter=0, seed=1)
    assert max(float(d[:, 1].max()) for d in dots) > 96
