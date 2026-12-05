import numpy as np
import pytest
from conftest import assert_deterministic

import doodla as dd

TONE_OPS = ["engrave", "pen_ink", "stipple", "carve", "line_screen"]


def ramp(n=128, density=1.0):
    """A horizontal ramp from black (left) to white (right), n x n pixels."""
    v = np.linspace(0.0, 1.0, n, dtype=np.float32)[None, :].repeat(n, 0)
    a = np.stack([v, v, v, np.ones_like(v)], -1)
    return dd.Layer.from_numpy(a, density=density)


def ink(layer):
    """Mean darkness per column band: left third, middle third, right third."""
    d = 1.0 - layer.numpy()[..., 0]
    n = d.shape[1] // 3
    return d[:, :n].mean(), d[:, n:2 * n].mean(), d[:, 2 * n:].mean()


@pytest.mark.parametrize("op", TONE_OPS)
def test_line_work_follows_the_tone(op):
    layer = ramp()
    getattr(layer, op)(spacing=4)
    dark, mid, light = ink(layer)
    assert dark > mid > light, (op, dark, mid, light)
    assert light < 0.2, (op, light)


@pytest.mark.parametrize("op", TONE_OPS)
def test_paths_come_back_and_leave_the_layer_alone(op):
    layer = ramp(96)
    before = layer.numpy().copy()
    paths = getattr(layer, op)(spacing=4, paths=True)
    assert isinstance(paths, list) and paths
    assert all(p.ndim == 2 and p.shape[1] == 3 for p in paths)
    assert np.array_equal(layer.numpy(), before)


def test_ink_lines_redraws_returned_paths():
    a, b = ramp(96), dd.Layer(96, 96, background="white")
    a.engrave(spacing=4, lines="parallel", layers=1)
    b.ink_lines(ramp(96).engrave(spacing=4, lines="parallel", layers=1, paths=True))
    assert np.abs(a.numpy() - b.numpy()).max() < 1e-4


def test_engraving_reproduces_a_flat_tone():
    for target in (0.2, 0.5, 0.8):
        f = dd.Field(np.full((64, 64), target, np.float32), extent=(0.0, 0.0, 128.0, 128.0))
        layer = dd.Layer(128, 128, background="white")
        layer.engrave(f, spacing=6, lines="parallel", color="black")
        got = 1.0 - layer.numpy()[16:-16, 16:-16, 0].mean()
        assert abs(got - target) < 0.05, (target, got)


def test_stipple_reproduces_a_flat_tone():
    for target in (0.15, 0.4, 0.7):
        f = dd.Field(np.full((64, 64), target, np.float32), extent=(0.0, 0.0, 192.0, 192.0))
        layer = dd.Layer(192, 192, background="white")
        layer.stipple(f, spacing=5, color="black")
        got = 1.0 - layer.numpy()[24:-24, 24:-24, 0].mean()
        assert abs(got - target) < 0.08, (target, got)


def test_lines_do_not_depend_on_density():
    """Parallel lines are laid out in document units: a 4x render, shrunk, matches."""
    lo = ramp(64, density=1.0)
    hi = dd.Layer.from_numpy(np.asarray(ramp(256).numpy()), density=4.0)
    for l in (lo, hi):
        l.engrave(spacing=8, lines="parallel", angle=0.3)
    small = hi.numpy().reshape(64, 4, 64, 4, 4).mean((1, 3))
    assert np.abs(small[..., 0] - lo.numpy()[..., 0]).mean() < 0.06


def test_fine_work_band_limits_to_its_tone():
    """Lines finer than two pixels settle to an even gray instead of moire."""
    f = dd.Field(np.full((32, 32), 0.5, np.float32), extent=(0.0, 0.0, 128.0, 128.0))
    layer = dd.Layer(128, 128, background="white")
    layer.engrave(f, spacing=1.1, lines="parallel", angle=0.2, color="black")
    v = layer.numpy()[16:-16, 16:-16, 0]
    assert abs(v.mean() - 0.5) < 0.08
    assert v.std() < 0.12


def test_guilloche_draws_a_closed_rosette_and_a_frame():
    layer = dd.Layer(200, 200, background="white")
    layer.guilloche(center=(100, 100), radius=80, inner=0.5, width=0.8)
    g = layer.numpy()[..., 0]
    assert g[100, 100] > 0.99  # the hole in the middle
    assert g[60:140, 20:40].mean() < 0.95  # the ring
    paths = layer.guilloche(shape="frame", size=20, width=0.8, paths=True)
    assert len(paths) >= 24


def test_flow_steers_form_lines():
    flow = dd.direction_flow(0.0, like=ramp(96)) if hasattr(dd, "direction_flow") else None
    if flow is None:
        pytest.skip("no direction_flow")
    paths = ramp(96).engrave(spacing=6, flow=flow, layers=1, paths=True)
    long = [p for p in paths if len(p) > 8]
    assert long
    for p in long:
        dx, dy = np.abs(np.diff(p[:, :2], axis=0)).sum(0)
        assert dx > 3 * dy


def test_errors_are_clear():
    layer = ramp(64)
    with pytest.raises(TypeError, match="source"):
        layer.engrave(source=3.0)
    with pytest.raises(ValueError, match="too fine"):
        layer.engrave(spacing=0.002)


def test_engraving_is_identical_across_thread_counts():
    assert_deterministic(
        """
        import numpy as np
        import doodla as dd

        @dd.program(size=(300, 300))
        def prog(p, seed: int = 4):
            g = p.create_graphics(p.width, p.height)
            g.background(255)
            g.fill(0)
            g.circle(150, 150, 200)
            p.background(255)
            p.engrave(g, spacing=5, layers=3, dots=0.5)
            p.pen_ink(g, spacing=6, style="contour")
            p.pen_ink(g, spacing=7, style="scribble")
            p.carve(g, spacing=10, style="woodcut")
            p.stipple(g, spacing=6)

        img = dd.render(prog, width=300)
        """
    )


def test_preview_matches_the_final_render():
    """A small render and a large one, shrunk to the same size, agree in tone."""
    from PIL import Image

    @dd.program(size=("2in", "2in"))
    def prog(p, seed: int = 1):
        g = p.create_graphics(p.width, p.height)
        g.background(255)
        g.fill(30)
        g.circle(p.width * 0.45, p.height * 0.5, p.width * 0.6)
        g.fill(140)
        g.rect(p.width * 0.6, p.height * 0.1, p.width * 0.3, p.height * 0.8)
        p.background(255)
        p.engrave(g, spacing="0.04in")

    def toned(px):
        a = (dd.render(prog, width=px, facts=False).numpy()[..., 0] * 255).astype(np.uint8)
        return np.asarray(Image.fromarray(a).resize((24, 24), Image.Resampling.BOX), np.float32) / 255

    assert np.abs(toned(240) - toned(960)).mean() < 0.04


def _shaded_field(w=240, h=240):
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xs + 0.5 - w * 0.5) / (w * 0.36)
    v = (ys + 0.5 - h * 0.5) / (h * 0.36)
    rr = u * u + v * v
    z = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    lam = np.clip(-0.55 * u - 0.55 * v + 0.63 * z, 0.0, 1.0)
    dark = np.where(rr < 1.0, 1.0 - (0.1 + 0.9 * lam), 0.72).astype(np.float32)
    return dd.Field(dark, extent=(0.0, 0.0, float(w), float(h)))


@pytest.mark.parametrize(
    ("op", "kw"),
    [
        ("engrave", dict(lines="form", layers=2, dots=0.5, spacing=6)),
        ("engrave", dict(lines="across", layers=2, spacing=6)),
        ("engrave", dict(lines="concentric", layers=1, spacing=6)),
        ("stipple", dict(spacing=5)),
        ("carve", dict(style="woodcut", spacing=10)),
        ("carve", dict(style="linocut", spacing=10)),
        ("pen_ink", dict(style="crosshatch", spacing=6)),
        ("pen_ink", dict(style="contour", spacing=6)),
        ("pen_ink", dict(style="scribble", spacing=6)),
        ("line_screen", dict(layout="spiral", spacing=6)),
        ("line_screen", dict(layout="circles", modulate="wave", spacing=6)),
        ("guilloche", dict(shape="rosette", radius=90)),
        ("guilloche", dict(shape="frame", size=18)),
    ],
)
def test_region_matches_full_render(op, kw):
    """A cropped region render matches the full render line for line (and dot for dot)."""
    field = _shaded_field(240, 240)

    @dd.program(size=(240, 240))
    def prog(p, seed: int = 7):
        p.background(255)
        if op == "guilloche":
            p.guilloche(**kw)
        else:
            getattr(p, op)(field, **kw)

    full = dd.render(prog, density=1.0, facts=False).numpy()
    crop = dd.render(prog, density=1.0, region=(60.0, 50.0, 110.0, 100.0), facts=False).numpy()
    ref = full[50:150, 60:170]
    assert crop.shape == ref.shape
    assert np.abs(crop - ref).max() < 1e-4, (op, kw, float(np.abs(crop - ref).max()))


def test_region_matches_full_render_with_graphics_source():
    """Region renders using an offscreen graphics layer source match full renders."""
    @dd.program(size=(240, 240))
    def prog(p, seed: int = 3):
        g = p.create_graphics(p.width, p.height)
        g.background(35)
        g.no_stroke()
        g.fill(230)
        g.circle(120, 120, 140)
        g.fill(40)
        g.circle(100, 110, 22)
        g.circle(142, 110, 22)
        p.background(255)
        p.engrave(g, lines="across", layers=2, spacing=6)

    full = dd.render(prog, density=1.0, facts=False).numpy()
    crop = dd.render(prog, density=1.0, region=(55.0, 55.0, 120.0, 110.0), facts=False).numpy()
    ref = full[55:165, 55:175]
    assert np.abs(crop - ref).max() < 1e-4


@pytest.mark.parametrize("style", ["woodcut", "linocut"])
def test_carve_preserves_dark_features_in_bright_surround(style):
    """Small dark features (eyes, mouth) inside a bright face remain bold black shapes."""
    h, w = 200, 200
    dark = np.full((h, w), 0.12, np.float32)
    # Two eyes and a mouth inside a bright face.
    ys, xs = np.mgrid[0:h, 0:w]
    eye_l = (xs - 74) ** 2 + (ys - 82) ** 2 < 9 ** 2
    eye_r = (xs - 126) ** 2 + (ys - 82) ** 2 < 9 ** 2
    mouth = ((xs - 100) / 22.0) ** 2 + ((ys - 134) / 6.0) ** 2 < 1.0
    dark[eye_l | eye_r] = 0.80
    dark[mouth] = 0.75
    field = dd.Field(dark, extent=(0.0, 0.0, float(w), float(h)))

    layer = dd.Layer(w, h, background="white")
    layer.carve(field, style=style, spacing=12, color="black")
    ink_map = 1.0 - layer.numpy()[..., 0]
    assert ink_map[eye_l].mean() > 0.65, (style, float(ink_map[eye_l].mean()))
    assert ink_map[eye_r].mean() > 0.65, (style, float(ink_map[eye_r].mean()))
    assert ink_map[mouth].mean() > 0.55, (style, float(ink_map[mouth].mean()))
    # Surrounding bright cheek stays predominantly white.
    assert ink_map[20:50, 20:50].mean() < 0.15

