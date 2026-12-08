"""Edge cases: translucent shapes, transparent layers, extreme parameters and
resampling corner cases."""

import numpy as np
import pytest

import doodla as dd

L = dd.Layer.from_numpy


def opaque(h, w, v=0.0):
    a = np.full((h, w, 4), v, np.float32)
    a[..., 3] = 1
    return a


def translucent_square(n=64, lo=16, hi=48, alpha=0.4):
    a = np.zeros((n, n, 4), np.float32)
    a[lo:hi, lo:hi] = [1, 1, 1, alpha]
    return a


# -- Light -----------------------------------------------------------------------


def test_radial_aberration_stays_finite_at_any_strength():
    # 12 x 16: corner radius 10. At strength 22.5 one spectral sample is offset by
    # exactly -10, where a 1 / (1 + offset / radius) scale divides by zero.
    for st in (22.5, 25, 60):
        layer = L(opaque(16, 12, 0.5))
        layer.chromatic_aberration(strength=st)
        px = layer.numpy(premultiplied=True)
        assert np.isfinite(px).all(), st
        assert px[..., 3].min() > 0.99, st
        assert abs(px[..., 0].mean() - 0.5) < 0.05, st


@pytest.mark.parametrize("op", ["glow", "bloom", "halation", "soft_focus", "light_rays", "anamorphic_streaks"])
def test_light_on_a_transparent_layer_survives_compositing(op):
    a = np.zeros((48, 48, 4), np.float32)
    a[20:28, 20:28] = 1
    layer = L(a)
    kw = {"glow": dict(radius=10, strength=2)}.get(op, {})
    getattr(layer, op)(**kw)
    px = layer.numpy(premultiplied=True)
    # Wherever light landed on transparency, alpha carries it (no color on zero alpha).
    clear = px[..., 3] < 0.999
    assert (px[..., :3].max(axis=-1)[clear] <= px[..., 3][clear] + 1e-4).all()
    canvas = dd.Canvas(48, 48)
    canvas.background(0)
    canvas.image(layer, 0, 0)
    out = canvas.numpy()
    ring = np.ones((48, 48), bool)
    ring[18:30, 18:30] = False
    assert out[..., 0][ring].max() > 0.02, op


def test_glow_halo_over_black_matches_glow_on_black():
    a = np.zeros((32, 32, 4), np.float32)
    a[12:20, 12:20] = 1
    layer = L(a)
    layer.glow(radius=10, strength=2)
    canvas = dd.Canvas(32, 32)
    canvas.background(0)
    canvas.image(layer, 0, 0)
    scene = L(opaque(32, 32))
    scene_a = scene.numpy()
    scene_a[12:20, 12:20, :3] = 1
    scene = L(scene_a)
    scene.glow(radius=10, strength=2)
    np.testing.assert_allclose(canvas.numpy()[..., :3], scene.numpy()[..., :3], atol=0.01)


def test_encoded_light_uses_encoded_threshold_and_tint():
    layer = L(opaque(32, 32, 0.5))
    layer.bloom(threshold=0.6, knee=0, radius=4, strength=1, linear=False)
    assert abs(layer.numpy()[16, 16, 0] - 0.5) < 1e-4
    layer = L(opaque(32, 32, 0.5))
    layer.glow(radius=3, strength=1, color="#808080", linear=False)
    assert abs(layer.numpy()[16, 16, 0] - (0.5 + 0.5 * 128 / 255)) < 0.01


def test_tilted_streaks_keep_highlights_near_corners():
    a = opaque(64, 64)
    a[2:6, 2:6, :3] = 1
    base = a[..., :3].sum()
    gains = []
    for ang in (0.0, np.pi / 4):
        layer = L(a.copy())
        layer.anamorphic_streaks(length=20, angle=ang)
        gains.append(layer.numpy()[..., :3].sum() - base)
    assert gains[1] > 0.5 * gains[0] > 10


# -- Layer styles ------------------------------------------------------------------


@pytest.mark.parametrize("op,kw", [
    ("outline", dict(width=4, effect_only=True)),
    ("bevel", dict(size=4, effect_only=True)),
    ("neon", dict(width=4)),
])
def test_translucent_shapes_keep_their_styles(op, kw):
    layer = L(translucent_square())
    getattr(layer, op)(**kw)
    assert layer.numpy()[..., 3].max() > 0.5


def test_outline_of_a_translucent_shape_is_a_ring():
    layer = L(translucent_square(32, 8, 24))
    layer.outline(width=4, position="center", effect_only=True)
    px = layer.numpy()
    assert px[16, 16, 3] < 0.01  # middle untouched
    assert px[16, 8, 3] > 0.95  # on the edge
    # Outside outline: opaque ring, the translucent fill keeps its own alpha.
    layer = L(translucent_square(32, 8, 24))
    layer.outline(width=3, color="red")
    px = layer.numpy()
    assert abs(px[16, 16, 3] - 0.4) < 1e-4
    assert px[16, 6, 3] > 0.99 and px[16, 6, 0] > 0.99


def test_outline_of_an_opaque_shape_is_unchanged_inside():
    a = np.zeros((32, 32, 4), np.float32)
    a[8:24, 8:24] = [0.2, 0.4, 0.9, 1.0]
    layer = L(a)
    layer.outline(width=3, position="inside", color="#ff000080")
    px = layer.numpy()
    assert abs(px[9, 16, 3] - 1) < 1e-5  # alpha kept under a translucent inside outline
    assert px[9, 16, 0] > 0.55 and px[16, 16, 0] < 0.25


def test_bevel_paint_applies_color_alpha_once():
    a = np.zeros((48, 48, 4), np.float32)
    a[12:36, 12:36] = 1
    peaks = []
    for c in ("white", "#ffffff80"):
        layer = L(a.copy())
        layer.bevel(size=4, style="chisel", light_angle=0, light_elevation=0, highlight_color=c, highlight_opacity=1,
                    shadow_opacity=0, effect_only=True)
        peaks.append(layer.numpy()[..., 3].max())
    assert abs(peaks[1] / peaks[0] - 128 / 255) < 0.01


def test_neon_takes_effect_only():
    a = np.zeros((32, 32, 4), np.float32)
    a[8:24, 8:24] = 1
    with_fill = L(a.copy()).neon(fill=1).numpy()
    alone = L(a.copy()).neon(fill=1, effect_only=True).numpy()
    c = with_fill.shape[0] // 2
    assert alone[c, c, 3] < 0.97 and with_fill[c, c, 3] > 0.99


def test_pattern_tiles_shrink_in_linear_light():
    tile = L(np.array([[[0, 0, 0, 1], [1, 1, 1, 1]]], np.float32))
    layer = L(opaque(16, 16, 1.0))
    layer.pattern_overlay(tile=tile, size=0.5, angle=0, opacity=1)
    assert abs(layer.numpy()[8, 8, 0] - 0.7354) < 0.01
    layer = L(opaque(16, 16, 1.0))
    layer.pattern_overlay(tile=tile, size=0.5, angle=0, opacity=1, linear=False)
    assert abs(layer.numpy()[8, 8, 0] - 0.5) < 0.01


def test_styles_refuse_growth_that_cannot_fit():
    a = np.zeros((32, 32, 4), np.float32)
    a[8:24, 8:24] = 1
    with pytest.raises(ValueError, match="drop_shadow"):
        L(a).drop_shadow(shadow_offset=(1e6, 1e6), blur=0)


# -- Distortions -------------------------------------------------------------------


def test_squeezed_strip_is_not_blurred_across():
    layer = L(np.ones((1, 64, 4), np.float32))
    layer.perspective([(0, 0), (4, 0), (4, 1), (0, 1)], edges="transparent", linear=False)
    px = layer.numpy()[0, :, 3]
    assert (px[:4] > 0.99).all() and px[5:].max() < 0.01


def test_wrap_keeps_odd_periods_when_minifying():
    a = opaque(6, 5)
    a[:, 0, :3] = 1
    one = L(a.copy())
    one.perspective([(0, 0), (2.5, 0), (2.5, 3), (0, 3)], edges="wrap", linear=False)
    two = L(a.copy())
    two.perspective([(-2.5, 0), (0, 0), (0, 3), (-2.5, 3)], edges="wrap", linear=False)
    np.testing.assert_allclose(one.numpy(), two.numpy(), atol=0.02)


@pytest.mark.parametrize("linear", [False, True])
def test_cubic_overshoot_leaves_no_color_without_alpha(linear):
    a = np.array([[[0, 0, 0, 1], [1, 0, 0, 1 / 16], [0, 0, 0, 0], [0, 0, 0, 1]]], np.float32)
    layer = L(a)
    layer.offset(0.5, 0, linear=linear)
    px = layer.numpy(premultiplied=True)
    assert (px[..., :3] <= px[..., 3:] + 1e-6).all()


def test_mesh_warp_extends_past_the_mesh():
    layer = L(np.ones((8, 8, 4), np.float32))
    layer.mesh_warp(points=[(2, 2), (6, 2), (2, 6), (6, 6)], cols=1, rows=1, edges="extend")
    assert layer.numpy()[..., 3].min() > 0.99
    layer = L(np.ones((8, 8, 4), np.float32))
    layer.mesh_warp(points=[(2, 2), (6, 2), (2, 6), (6, 6)], cols=1, rows=1, edges="transparent")
    assert layer.numpy()[0, 0, 3] < 0.01


def test_degenerate_perspective_is_an_error():
    with pytest.raises(ValueError, match="degenerate"):
        L(np.ones((8, 8, 4), np.float32)).perspective([(0, 0), (4, 2), (4, 4), (4, 6)])


def test_crt_without_scanlines_keeps_detail_between_lines():
    a = opaque(12, 12)
    a[3, 6, :3] = 1
    layer = L(a)
    layer.crt(curvature=0, scanlines=0, phosphor=0, glow=0, vignette=0, noise=0)
    assert layer.numpy()[3, 6, 0] > 0.9


def test_wave_sweeps_its_direction_and_phase():
    spec = {p["name"]: p for p in next(s for s in dd.ops() if s["name"] == "wave")["params"]}
    assert spec["angle"]["sweep"] and spec["phase"]["sweep"]


# -- Rendering ---------------------------------------------------------------------


@dd.program(size=(40, 30))
def shadow_past_the_corner(p):
    p.background(255)
    g = p.layer("ink")
    g.no_stroke()
    g.fill(0, 0, 255)
    g.rect(20, 15, 20, 15)
    g.drop_shadow(shadow_offset=(6, 6), blur=1, opacity=1)


def test_expanded_render_keeps_growth_right_and_below():
    plain = dd.render(shadow_past_the_corner, density=2, facts=False)
    wide = dd.render(shadow_past_the_corner, density=2, expand=True, facts=False)
    assert plain.size == (80, 60)
    # The shadow reaches about 6 + 3.5 + 1 units past the right and bottom edges.
    assert wide.size[0] >= 80 + 2 * 9 and wide.size[1] >= 60 + 2 * 9
    px = wide.numpy()
    ox, oy = round(-wide.origin[0] * 2), round(-wide.origin[1] * 2)
    # Shadow just past the document's bottom-right corner, at (43, 33).
    assert px[oy + 66, ox + 86, 3] > 0.9 and px[oy + 66, ox + 86, :3].max() < 0.1
