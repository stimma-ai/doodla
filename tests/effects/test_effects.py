import inspect

import numpy as np
import pytest

import doodla as dd

DISTORT = ["displace", "wave", "ripple", "twirl", "pinch", "bulge", "spherize", "polar", "perspective",
           "mesh_warp", "lens_distortion", "kaleidoscope", "mirror", "offset", "turbulent_displace", "liquify"]
LIGHT = ["bloom", "glow", "halation", "light_leak", "vignette", "chromatic_aberration", "light_rays",
         "anamorphic_streaks", "soft_focus", "lens_flare"]
STYLES = ["drop_shadow", "inner_shadow", "outer_glow", "inner_glow", "outline", "bevel", "color_overlay",
          "gradient_overlay", "pattern_overlay", "long_shadow", "neon"]


def checker(n=64, cell=8):
    y, x = np.mgrid[0:n, 0:n]
    v = (((x // cell) + (y // cell)) % 2).astype(np.float32)
    a = np.ones((n, n, 4), np.float32)
    a[..., :3] = v[..., None]
    return dd.Layer.from_numpy(a)


def square(n=64, lo=20, hi=44):
    a = np.zeros((n, n, 4), np.float32)
    a[lo:hi, lo:hi] = [0.2, 0.4, 0.9, 1.0]
    return dd.Layer.from_numpy(a)


def test_every_op_is_registered_with_docs():
    specs = {s["name"]: s for s in dd.ops()}
    for name in DISTORT + LIGHT + STYLES:
        assert name in specs, name
        assert specs[name]["doc"], name
        method = getattr(dd.Layer, name)
        assert "mask" in inspect.signature(method).parameters
    assert dd.Layer.dropShadow is not None


def test_offset_wraps_and_returns_the_layer():
    layer = checker()
    before = layer.numpy()
    out = layer.offset(8, 0, linear=False)
    assert out is layer
    assert np.allclose(layer.numpy()[:, 8:], before[:, :-8], atol=1e-5)


def test_distortions_accept_units_and_fields():
    layer = checker()
    layer.wave(amplitude="2px", wavelength="0.25in")
    field = dd.Field(np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64))
    checker().displace(field, distance=4)
    checker().liquify(flow=field, distance=6)
    checker().perspective([(5, 5), (60, 0), (64, 64), (0, 58)])
    with pytest.raises(ValueError, match="4 points"):
        checker().perspective([(0, 0), (1, 1)])
    with pytest.raises(TypeError, match="flow Field or a path"):
        checker().liquify()


def test_minified_checker_does_not_alias():
    layer = checker(256, 1)
    layer.perspective([(0, 0), (16, 0), (16, 16), (0, 16)], linear=False)
    px = layer.numpy()[2:14, 2:14, 0]
    assert abs(px.mean() - 0.5) < 0.05 and px.std() < 0.05


def test_light_ops_add_light_to_a_dark_scene():
    a = np.zeros((64, 64, 4), np.float32)
    a[..., 3] = 1
    a[28:36, 28:36, :3] = 1
    for name in ["bloom", "glow", "halation", "anamorphic_streaks", "lens_flare", "light_rays"]:
        layer = dd.Layer.from_numpy(a)
        getattr(layer, name)()
        assert layer.numpy()[..., :3].sum() > a[..., :3].sum(), name


def test_outline_ring_and_effect_only():
    layer = square().outline(4, color="red")
    px = layer.numpy()
    assert px[32, 18, 3] > 0.99 and px[32, 18, 0] > 0.99  # ring
    assert np.allclose(px[32, 32], [0.2, 0.4, 0.9, 1.0], atol=1e-5)  # inside kept
    ring = square().outline(4, color="red", effect_only=True).numpy()
    assert ring[32, 32, 3] < 0.01 and ring[32, 18, 3] > 0.99


def test_drop_shadow_beneath_and_color_overlay_keeps_alpha():
    layer = square().drop_shadow(dx=6, dy=6, blur=1)
    px = layer.numpy()
    assert np.allclose(px[32, 32], [0.2, 0.4, 0.9, 1.0], atol=1e-5)
    assert px[47, 47, 3] > 0.3
    c = square().color_overlay("#00ff00").numpy()
    assert np.allclose(c[32, 32], [0, 1, 0, 1], atol=1e-5) and c[5, 5, 3] == 0


def test_styles_stack_and_gradient_colors():
    layer = square().gradient_overlay(["#ffe08a", "#c86b12"]).bevel(size=4).outline(2).drop_shadow()
    assert np.isfinite(layer.numpy()).all()
    with pytest.raises(ValueError, match="at least two"):
        square().gradient_overlay(["red"])


STYLIZE = ["dither", "pixelate", "mosaic", "crystallize", "find_edges", "gray_emboss", "oil_paint", "cartoon",
           "pointillize", "solarize", "glitch", "crt", "vhs"]


def photo_like(n=64):
    y, x = np.mgrid[0:n, 0:n] / n
    a = np.ones((n, n, 4), np.float32)
    a[..., 0] = x
    a[..., 1] = 0.5 + 0.4 * np.sin(8 * y)
    a[..., 2] = 1 - x * y
    return dd.Layer.from_numpy(a)


def test_every_stylize_op_runs_deterministically():
    for name in STYLIZE:
        a = getattr(photo_like(), name)().numpy()
        b = getattr(photo_like(), name)().numpy()
        assert np.isfinite(a).all(), name
        assert np.array_equal(a, b), name


def test_dither_to_a_palette_uses_only_its_colors():
    pal = ["#000000", "#ff0000", "#ffffff"]
    for method in ["ordered", "blue_noise", "floyd_steinberg", "atkinson"]:
        px = photo_like().dither(method, palette=pal).numpy()[..., :3].reshape(-1, 3)
        colors = {tuple(np.round(c, 4)) for c in px}
        assert colors <= {(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 1.0)}, method


def test_pixelate_blocks_are_flat():
    px = photo_like().pixelate(16).numpy()
    block = px[0:16, 0:16]
    assert np.allclose(block, block[0, 0], atol=1e-5)
