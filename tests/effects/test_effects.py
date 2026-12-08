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
    layer = square().drop_shadow(shadow_offset=(6, 6), blur=1)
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


def test_styles_grow_past_tightly_cropped_layer_bounds():
    tight = dd.Layer.from_numpy(np.full((24, 24, 4), [0.9, 0.3, 0.2, 1.0], np.float32))
    # Drop shadow must grow right/bottom/all around and stay aligned in document space.
    shadowed = dd.Layer.copy(tight).drop_shadow(shadow_offset=(10, 12), blur=6, opacity=0.9)
    x0, y0, x1, y1 = shadowed.extent
    assert x0 < 0 and y0 < 0 and x1 > 24 and y1 > 24
    ox, oy = round(-x0 * shadowed.density), round(-y0 * shadowed.density)
    px = shadowed.numpy()
    # Original tight square is intact at its exact document coordinates (0..24, 0..24).
    assert np.allclose(px[oy + 12, ox + 12], [0.9, 0.3, 0.2, 1.0], atol=1e-4)
    # Shadow draws beyond the original right and bottom edges.
    assert px[oy + 28, ox + 28, 3] > 0.25

    # Outer glow and outside outline also grow past all four edges.
    glowed = dd.Layer.copy(tight).outer_glow(radius=12, color="#ffdd44", opacity=1.0)
    assert glowed.extent[0] < 0 and glowed.extent[1] < 0 and glowed.extent[2] > 24 and glowed.extent[3] > 24
    outlined = dd.Layer.copy(tight).outline(8, position="outside", color="#111111")
    assert outlined.extent[0] <= -8 and outlined.extent[2] >= 32
    ox2, oy2 = round(-outlined.extent[0] * outlined.density), round(-outlined.extent[1] * outlined.density)
    opx = outlined.numpy()
    assert opx[oy2 - 4, ox2 + 12, 3] > 0.95  # outline above original top edge
    assert np.allclose(opx[oy2 + 12, ox2 + 12], [0.9, 0.3, 0.2, 1.0], atol=1e-4)


def test_drop_shadow_on_edge_text_in_program_stays_aligned_and_unclipped():
    grown = []

    @dd.program(size=(200, 120))
    def edge_label(canvas):
        canvas.background("white")
        g = canvas.layer("label")
        # Place a solid badge right against the left/top edges and text near the right edge
        # so the shadow extends past the canvas bounds while staying aligned on canvas.
        g.no_stroke()
        g.fill("#1f6feb")
        g.rect(0, 0, 60, 40)
        g.text("Hi", 185, 70, font_size=36, align="center", valign="center", fill="#1f6feb")
        g.drop_shadow(shadow_offset=(14, 12), blur=8, opacity=0.85, color="#000000")
        grown.append(g.extent)

    res = edge_label.render(width=200)
    ex = grown[-1]
    assert ex[0] < 0 and ex[1] < 0 and ex[0] + ex[2] > 200 and ex[1] + ex[3] > 120
    # Composited output still places the blue badge at (0..60, 0..40) and renders its shadow.
    out = res.layer.numpy()
    assert out[20, 20, 2] > 0.8 and out[20, 20, 0] < 0.25  # blue badge aligned at (20, 20)
    assert out[46, 66, 0] < 0.7  # darkened by shadow beyond the badge
    # With expand=True, the grown layer origin extends past (0, 0).
    expanded = edge_label.render(width=200, expand=True)
    lbl = expanded.layers["label"]
    assert lbl.extent[0] < 0 and lbl.extent[1] < 0


def test_outline_sharp_miter_limit_parameter():
    # Sharp acute triangle pointing up.
    a = np.zeros((160, 160, 4), np.float32)
    yy, xx = np.mgrid[0:160, 0:160]
    inside = (yy >= 60) & (yy <= 130) & (np.abs(xx - 80) <= (yy - 60) * 0.22)
    a[inside] = [1.0, 1.0, 1.0, 1.0]
    lo = dd.Layer.from_numpy(a).outline(12, position="outside", corners="sharp", miter_limit=2.0, color="red")
    hi = dd.Layer.from_numpy(a).outline(12, position="outside", corners="sharp", miter_limit=8.0, color="red")
    # Measure highest drawn row in document coordinates.
    def top_doc_y(layer):
        ys = np.where(layer.numpy()[..., 3] > 0.5)[0]
        return layer.extent[1] + ys.min() / layer.density

    assert top_doc_y(hi) < top_doc_y(lo) - 10.0


def test_bloom_strong_wide_lifts_darkness_more_than_default():
    a = np.zeros((256, 256, 4), np.float32)
    a[..., 3] = 1.0
    a[116:140, 116:140, :3] = 1.0
    mild = dd.Layer.from_numpy(a).bloom().numpy()
    strong = dd.Layer.from_numpy(a).bloom(threshold=0.6, strength=1.6, radius=90).numpy()
    # Far from the 24x24 lamp (at distance ~72 px), strong wide bloom visibly lifts the dark surround.
    assert strong[56, 128, 0] > mild[56, 128, 0] * 1.4
    assert strong[56, 128, 0] > 0.10


def test_inner_glow_visible_at_defaults():
    layer = square(n=128, lo=24, hi=104).inner_glow(color="#ffe08a")
    px = layer.numpy()
    # Near the inner edge (x=28, y=64) should be noticeably brighter/warmer than the center (64, 64).
    assert px[64, 28, 0] > px[64, 64, 0] + 0.25


def test_error_diffusion_and_stylize_identical_across_thread_counts():
    import os
    import subprocess
    import sys

    code = (
        "import numpy as np, doodla as dd, hashlib\n"
        "y, x = np.mgrid[0:96, 0:96] / 96.0\n"
        "a = np.ones((96, 96, 4), np.float32)\n"
        "a[..., 0], a[..., 1], a[..., 2] = x, 0.5 + 0.4 * np.sin(8 * y), 1 - x * y\n"
        "out = []\n"
        "for m in ['floyd_steinberg', 'atkinson', 'blue_noise']:\n"
        "    out.append(hashlib.sha256(dd.Layer.from_numpy(a).dither(m).numpy().tobytes()).hexdigest())\n"
        "out.append(hashlib.sha256(dd.Layer.from_numpy(a).oil_paint().numpy().tobytes()).hexdigest())\n"
        "out.append(hashlib.sha256(dd.Layer.from_numpy(a).cartoon().numpy().tobytes()).hexdigest())\n"
        "print(','.join(out))\n"
    )
    h1 = subprocess.check_output(
        [sys.executable, "-c", code], env={**os.environ, "RAYON_NUM_THREADS": "1"}, text=True
    ).strip()
    h4 = subprocess.check_output(
        [sys.executable, "-c", code], env={**os.environ, "RAYON_NUM_THREADS": "4"}, text=True
    ).strip()
    assert h1 == h4

