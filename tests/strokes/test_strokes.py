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
    out = getattr(layer, op)(wave(), size=6)
    assert out is layer
    assert darkness(layer) > 40
    assert np.isfinite(layer.numpy()).all()


def test_pastel_shows_on_dark_paper():
    layer = paper(bg="#202830")
    before = layer.numpy()[..., 0].sum()
    layer.pastel(wave(), size=8)
    assert layer.numpy()[..., 0].sum() > before + 100


def test_pressure_widens_a_pointed_pen():
    light, heavy = paper(), paper()
    light.pen(wave(), size=8, pressure=0.2, profile="even")
    heavy.pen(wave(), size=8, pressure=1.0, profile="even")
    assert darkness(heavy) > darkness(light) * 1.8


def test_pressure_column_and_batches():
    pts = np.column_stack([wave(), np.linspace(0.1, 1.0, 64)])
    layer = paper()
    layer.pen(pts, size=8)
    px = layer.numpy()
    # Thin at the light start, wide at the heavy end.
    col = lambda x: (px[:, x, 0] < 0.5).sum()
    assert col(150) > col(14)
    batch = paper()
    batch.marker([wave(y=20, amp=4), wave(y=60, amp=4)])
    assert darkness(batch) > 2 * darkness(paper().marker(wave(y=20, amp=4))) * 0.9


def test_marker_overlap_darkens_and_watercolor_merges_when_wet_together():
    a = paper()
    a.marker(np.array([[20, 40], [140, 40]]), size=10)
    once = a.numpy()[40, 80, 0]
    a.marker(np.array([[80, 10], [80, 70]]), size=10)
    assert a.numpy()[40, 80, 0] < once - 0.05
    # Two strokes in one call are wet together: no extra darkening where they cross.
    together = paper()
    together.watercolor([np.array([[20, 40], [140, 40]]), np.array([[80, 10], [80, 70]])], size=14, granulation=0)
    apart = paper()
    apart.watercolor(np.array([[20, 40], [140, 40]]), size=14, granulation=0)
    apart.watercolor(np.array([[80, 10], [80, 70]]), size=14, granulation=0)
    assert together.numpy()[40, 80, 0] > apart.numpy()[40, 80, 0] + 0.05


def test_deterministic_and_seeded():
    def draw(seed):
        layer = paper()
        layer.brush(wave(), size=12, load=0.4, seed=seed)
        return layer.numpy()

    assert np.array_equal(draw(3), draw(3))
    assert not np.array_equal(draw(3), draw(4))


def test_preview_matches_final():
    """A low-density render looks like a downsampled high-density one."""
    lo, hi = paper(density=1), paper(density=4)
    for layer in (lo, hi):
        layer.pencil(wave(), size=3, side=0.5)
        layer.watercolor(wave(y=50, amp=6), size=12)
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
    layer.charcoal(np.array([[20, 40], [140, 40]]), size=10)
    before = layer.numpy().copy()
    layer.smudge(np.array([[80, 40], [80, 75]]), size=10)
    assert layer.numpy()[60, 80, 0] < before[60, 80, 0]
    layer.erase(np.array([[30, 40], [60, 40]]), size=14, ground="white")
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
    outlines = c.text_paths("Ab", 20, 80, size=70)
    layer = paper(200, 100)
    layer.pen(outlines, nib="broad", size=3)
    assert darkness(layer) > 200
    filled = paper(200, 100)
    filled.wash(outlines, color="#c0302a")
    assert darkness(filled) > 1000


def test_paper_sheet_drives_media():
    pts = np.array([[20, 40], [180, 40]], float)
    change = {}
    for stock in ("rough", "hot_press"):
        layer = paper(200, 80, density=3)
        sheet = layer.paper(stock=stock)
        before = layer.numpy()[..., 0].copy()
        layer.pencil(pts, side=1.0, size=4, pressure=0.6, paper=sheet)
        change[stock] = layer.numpy()[..., 0] - before
    # Rough paper leaves more of the sheet showing through than smooth paper.
    gaps = {k: float((d[100:140, 90:510] > -0.02).mean()) for k, d in change.items()}
    assert gaps["rough"] > gaps["hot_press"]
    with pytest.raises(TypeError, match="paper expects the dict"):
        paper().pencil(pts, paper=3)
