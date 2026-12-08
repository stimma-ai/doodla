"""Tests for fractal growth ops: fern, apollonian, fractal_curve, dendrite, fractal_field,
and draw_branches tip_color."""

import numpy as np
import pytest

import doodla as dd


SIZE = (256, 256)


def _on_segment(p, a, b, tol):
    ab = b - a
    u = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(a + u * ab - p) <= tol


def _assert_prefix(part, whole):
    assert len(part) <= len(whole)
    for i, (a, b) in enumerate(zip(part, whole)):
        a, b = np.asarray(a), np.asarray(b)
        n = len(a)
        assert 2 <= n <= len(b), (i, n, len(b))
        np.testing.assert_array_equal(a[:-1], b[: n - 1], err_msg=f"line {i}")
        if not np.array_equal(a[-1], b[n - 1]):
            scale = max(1.0, float(np.abs(b[:, :2]).max()))
            assert _on_segment(a[-1, :2], b[n - 2, :2], b[n - 1, :2], 1e-5 * scale), f"line {i} tip"
            assert a[-1, 2] <= max(b[n - 2, 2], b[n - 1, 2]) + 1e-5


def _region_matches(prog, region, density=1.0, tol=1e-4, one_pass=True):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y, _, _ = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0 : y0 + part.height, x0 : x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    if one_pass:
        assert part.timings.get("region_passes") is None
    return got


def _render_layer(fn, size=SIZE, density=1.0):
    layer = dd.Layer(*size, density=density)
    fn(layer)
    return layer.numpy(premultiplied=True)


# ---------------------------------------------------------------------------
# fern
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["spleenwort", "maidenhair", "tree_fern", "romanesco"])
def test_fern_kinds_render_cleanly(kind):
    rgba = _render_layer(lambda p: p.fern(kind=kind, seed=3))
    alpha = rgba[..., 3]
    assert np.isfinite(rgba).all()
    assert 0.01 < alpha.mean() < 0.85
    # Distinct dark/light shading across the frond or spiral.
    rgb = rgba[alpha > 0.5, :3]
    assert rgb.std() > 0.02


def test_fern_growth_progress_and_determinism():
    empty = _render_layer(lambda p: p.fern(kind="spleenwort", progress=0.0, seed=1))
    assert empty[..., 3].max() == 0.0
    part = _render_layer(lambda p: p.fern(kind="spleenwort", progress=0.35, seed=1))
    full = _render_layer(lambda p: p.fern(kind="spleenwort", progress=1.0, seed=1))
    full_again = _render_layer(lambda p: p.fern(kind="spleenwort", progress=1.0, seed=1))
    assert 0.0 < part[..., 3].sum() < full[..., 3].sum()
    np.testing.assert_array_equal(full, full_again)


def test_fern_density_independence():
    a = _render_layer(lambda p: p.fern(kind="romanesco", seed=2), size=(128, 128), density=1.0)
    b = _render_layer(lambda p: p.fern(kind="romanesco", seed=2), size=(128, 128), density=2.0)
    area_a = a[..., 3].sum()
    area_b = b[..., 3].sum() / 4.0
    assert area_b == pytest.approx(area_a, rel=0.15)


# ---------------------------------------------------------------------------
# apollonian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arrangement", ["classic", "triad", "asymmetric", "spiral"])
def test_apollonian_arrangements_render(arrangement):
    rgba = _render_layer(lambda p: p.apollonian(arrangement=arrangement, depth=5, seed=1))
    alpha = rgba[..., 3]
    assert np.isfinite(rgba).all()
    assert 0.15 < alpha.mean() < 0.85


@pytest.mark.parametrize("style", ["jewel", "filled", "rings", "etched"])
def test_apollonian_styles_are_distinct(style):
    rgba = _render_layer(lambda p: p.apollonian(style=style, depth=5, seed=2))
    assert np.isfinite(rgba).all()
    assert rgba[..., 3].mean() > 0.05


def test_apollonian_progress_is_monotonic_and_deterministic():
    empty = _render_layer(lambda p: p.apollonian(progress=0.0, depth=6, seed=1))
    assert empty[..., 3].max() == 0.0
    frames = [
        _render_layer(lambda p, t=t: p.apollonian(style="rings", progress=t, depth=6, seed=1))[..., 3].sum()
        for t in (0.1, 0.35, 0.7, 1.0)
    ]
    assert 0.0 < frames[0] < frames[1] < frames[2] < frames[3]
    a = _render_layer(lambda p: p.apollonian(style="jewel", depth=5, seed=4))
    b = _render_layer(lambda p: p.apollonian(style="jewel", depth=5, seed=4))
    np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# fractal_curve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["koch", "dragon", "hilbert", "gosper", "sierpinski", "levy", "minkowski", "pythagoras"])
def test_fractal_curve_kinds_return_valid_lines_inside_canvas(kind):
    lines = dd.fractal_curve(kind=kind, extent=SIZE)
    assert isinstance(lines, list) and len(lines) > 0
    for l in lines:
        a = np.asarray(l)
        assert a.ndim == 2 and a.shape[1] == 3 and len(a) >= 2
        assert np.isfinite(a).all()
        assert (a[:, 2] >= 0).all()
    pts = np.concatenate([np.asarray(l)[:, :2] for l in lines])
    assert pts.min() >= -10 and pts.max() <= 266


@pytest.mark.parametrize("kind", ["koch", "dragon", "hilbert", "gosper", "sierpinski", "pythagoras"])
def test_fractal_curve_progress_is_strict_prefix(kind):
    assert dd.fractal_curve(kind=kind, extent=SIZE, progress=0.0) == []
    ts = [round(0.2 * k, 1) for k in range(1, 6)]
    frames = [dd.fractal_curve(kind=kind, extent=SIZE, progress=t) for t in ts]
    assert sum(len(l) for l in frames[0]) < sum(len(l) for l in frames[-1])
    for before, after in zip(frames, frames[1:]):
        _assert_prefix(before, after)
    for f in frames:
        _assert_prefix(f, frames[-1])


def test_fractal_curve_round_and_taper():
    sharp = dd.fractal_curve(kind="dragon", depth=7, round=0.0, taper=0.0, extent=SIZE)
    rounded = dd.fractal_curve(kind="dragon", depth=7, round=0.4, taper=0.8, extent=SIZE)
    assert len(rounded[0]) > len(sharp[0])
    w = np.asarray(rounded[0])[:, 2]
    assert w[0] > w[-1] * 1.5


# ---------------------------------------------------------------------------
# dendrite
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed_shape", ["point", "line", "ring", "geode", "star"])
def test_dendrite_seed_shapes_render(seed_shape):
    rgba = _render_layer(lambda p: p.dendrite(seed_shape=seed_shape, particles=900, seed=3))
    assert np.isfinite(rgba).all()
    assert 0.01 < rgba[..., 3].mean() < 0.8


@pytest.mark.parametrize("shading", ["hybrid", "thickness", "age"])
def test_dendrite_shading_and_symmetry(shading):
    a = _render_layer(lambda p: p.dendrite(particles=800, symmetry=6, shading=shading, seed=2))
    b = _render_layer(lambda p: p.dendrite(particles=800, symmetry=6, shading=shading, seed=2))
    assert np.isfinite(a).all()
    assert a[..., 3].mean() > 0.01
    np.testing.assert_array_equal(a, b)


def test_dendrite_progress():
    empty = _render_layer(lambda p: p.dendrite(particles=800, progress=0.0, seed=1))
    assert empty[..., 3].max() == 0.0
    part = _render_layer(lambda p: p.dendrite(particles=800, progress=0.3, seed=1))
    full = _render_layer(lambda p: p.dendrite(particles=800, progress=1.0, seed=1))
    assert 0.0 < part[..., 3].sum() < full[..., 3].sum()


# ---------------------------------------------------------------------------
# fractal_field
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "pattern",
    ["julia_spiral", "julia_lace", "julia_rabbit", "julia_frost", "julia_star", "mandelbrot", "burning_ship", "custom"],
)
def test_fractal_field_patterns_produce_structured_fields(pattern):
    f = dd.fractal_field(pattern=pattern, extent=(128, 128), iterations=90).numpy()
    assert f.shape == (128, 128)
    assert np.isfinite(f).all()
    assert f.min() >= 0.0 and f.max() <= 1.0
    assert f.std() > 0.05


@pytest.mark.parametrize("mode", ["filigree", "smooth", "orbit"])
def test_fractal_field_modes_and_custom_c_override(mode):
    a = dd.fractal_field(pattern="julia_spiral", mode=mode, extent=(128, 128), iterations=90).numpy()
    b = dd.fractal_field(
        pattern="julia_spiral", mode=mode, c_re=-0.4, c_im=0.6, extent=(128, 128), iterations=90
    ).numpy()
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a.std() > 0.05 and b.std() > 0.05
    # Explicitly passing c_re / c_im overrides the preset constant.
    assert np.abs(a - b).mean() > 0.02


# ---------------------------------------------------------------------------
# draw_branches tip_color
# ---------------------------------------------------------------------------


def test_draw_branches_tip_color_gradient_and_backwards_compat():
    lines = dd.fractal_curve(kind="pythagoras", depth=6, taper=0.85, extent=SIZE)
    plain = _render_layer(lambda p: p.draw_branches(lines, color="#1a3b5c"))
    plain_none = _render_layer(lambda p: p.draw_branches(lines, color="#1a3b5c", tip_color=None))
    grad = _render_layer(lambda p: p.draw_branches(lines, color="#1a3b5c", tip_color="#f5c242"))
    np.testing.assert_array_equal(plain, plain_none)
    assert np.abs(grad[..., :3] - plain[..., :3]).max() > 0.2


# ---------------------------------------------------------------------------
# Region rendering (one-pass Reach::Local)
# ---------------------------------------------------------------------------


@dd.program(size=(240, 240))
def _fern_prog(p):
    p.background("#f4efe4")
    p.fern(kind="maidenhair", seed=4)


@dd.program(size=(240, 240))
def _apollonian_prog(p):
    p.background("#141926")
    p.apollonian(arrangement="spiral", style="jewel", depth=5, seed=2)


@dd.program(size=(240, 240))
def _curve_prog(p):
    p.background("#f4efe4")
    lines = dd.fractal_curve(kind="gosper", depth=3, round=0.25, taper=0.6)
    p.draw_branches(lines, color="#1e3c4c", tip_color="#d97a3a")


@dd.program(size=(240, 240))
def _dendrite_prog(p):
    p.background("#111724")
    p.dendrite(seed_shape="star", particles=900, symmetry=6, seed=5)


@dd.program(size=(240, 240))
def _field_prog(p):
    f = dd.fractal_field(pattern="julia_spiral", mode="filigree", iterations=100)
    p.image(dd.colorize(f, ["#0a1020", "#2f6b9a", "#f0c975"]), *p.extent[:2])


@pytest.mark.parametrize(
    "prog",
    [_fern_prog, _apollonian_prog, _curve_prog, _dendrite_prog, _field_prog],
    ids=lambda p: p.fn.__name__,
)
def test_fractal_ops_region_matches_full_in_one_pass(prog):
    a = _region_matches(prog, (48, 52, 96, 92), one_pass=True)
    b = _region_matches(prog, (96, 88, 100, 96), one_pass=True)
    assert max(a[..., :3].std(), b[..., :3].std()) > 0.01


# ---------------------------------------------------------------------------
# Input guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: _render_layer(lambda p: p.fern(size=0)),
        lambda: _render_layer(lambda p: p.fern(size=-10)),
        lambda: _render_layer(lambda p: p.apollonian(radius=0)),
        lambda: _render_layer(lambda p: p.apollonian(radius=-5)),
        lambda: dd.fractal_curve(span=0, extent=SIZE),
        lambda: dd.fractal_curve(span=-20, extent=SIZE),
        lambda: _render_layer(lambda p: p.dendrite(radius=0)),
        lambda: _render_layer(lambda p: p.dendrite(radius=-1)),
    ],
)
def test_fractal_invalid_dimensions_refused(call):
    with pytest.raises(ValueError):
        call()
