"""Regression tests for the review of the relief family: each test reproduces a
reported defect with the smallest input that showed it."""

import math

import numpy as np
import pytest

import doodla as dd


def ground(w, h, value=0.5, alpha=1.0, density=1.0):
    a = np.zeros((h, w, 4), np.float32)
    a[..., :3] = value * alpha
    a[..., 3] = alpha
    return dd.Layer.from_numpy(a, density=density)


def region_matches(prog, region, atol, **kw):
    full = dd.render(prog, density=1, facts=False, **kw).numpy()
    part = dd.render(prog, density=1, region=region, facts=False, **kw).numpy()
    x, y, w, h = region
    ref = full[y : y + h, x : x + w]
    err = np.abs(ref - part).max()
    assert err < atol, err


# --- high ---------------------------------------------------------------------


def test_clear_spot_gloss_keeps_transparency():
    cov = np.zeros((32, 32), np.float32)
    cov[8:24, 8:24] = 1
    shape = dd.Field(cov, extent=(0, 0, 32, 32))
    clear = dd.Layer(32, 32)
    clear.spot_gloss(shape, shine=0, deepen=0, thickness=0)
    assert clear.numpy()[16, 16, 3] == 0.0
    half = ground(32, 32, 0.5, alpha=0.5)
    half.spot_gloss(shape)
    assert abs(half.numpy()[16, 16, 3] - 0.5) < 1e-4


@dd.program(size=(320, 120), inch=100)
def _foil_rect(p):
    p.background(40)
    cov = np.zeros((120, 320), np.float32)
    cov[20:100, 20:300] = 1
    p.foil(dd.Field(cov, extent=(0, 0, 320, 120)), texture=0, deboss=0)


@dd.program(size=(320, 120), inch=100)
def _gloss_rect(p):
    p.background(200, 40, 40)
    cov = np.zeros((120, 320), np.float32)
    cov[20:100, 20:300] = 1
    p.spot_gloss(dd.Field(cov, extent=(0, 0, 320, 120)))


def test_foil_and_gloss_reflections_do_not_move_in_a_region():
    region_matches(_foil_rect, (210, 45, 32, 30), 0.02)
    region_matches(_gloss_rect, (210, 45, 32, 30), 0.02)


def test_small_foil_stamp_matches_across_densities():
    def stamp(d):
        n = int(24 * d)
        cov = np.zeros((n, n), np.float32)
        cov[int(10 * d) : int(14 * d), int(10 * d) : int(14 * d)] = 1
        lay = ground(n, n, 0.2, density=d)
        lay.foil(dd.Field(cov, extent=(0, 0, 24, 24)), finish="mirror", texture=0, deboss=0, edge=0)
        return lay.numpy()

    lo, hi = stamp(1), stamp(4)
    hi = hi.reshape(24, 4, 24, 4, 4).mean((1, 3))
    assert np.abs(lo[11:13, 11:13] - hi[11:13, 11:13]).max() < 0.08


def _wall_height():
    h = np.zeros((96, 320), np.float32)
    h[:, 99:101] = 30
    return dd.Field(h, extent=(0, 0, 320, 96))


@dd.program(size=(320, 96), inch=100)
def _wall(p):
    p.background(128)
    p.relief(_wall_height(), light_angle="180deg", light_elevation="10deg", shadow=1, shadow_softness=0,
             specular=0, occlusion=0)


def test_region_keeps_shadow_from_outside_the_margin():
    full = dd.render(_wall, density=1, facts=False).numpy()
    assert full[45, 225, 0] < 0.47
    region_matches(_wall, (210, 30, 32, 30), 0.01)


def test_positioned_light_overhead_casts_shadows():
    h = np.zeros((64, 128), np.float32)
    h[:, 79:81] = 8
    hf = dd.Field(h, extent=(0, 0, 128, 64))
    kw = dict(light_position=(64, 32, 10), shadow_softness=0, specular=0, occlusion=0)
    a = ground(128, 64, 0.5).relief(hf, shadow=0, **kw).numpy()
    b = ground(128, 64, 0.5).relief(hf, shadow=1, **kw).numpy()
    # The ray from x = 96 to the light crosses the wall; x = 40 sees the light unobstructed.
    assert b[32, 96, 0] < a[32, 96, 0] - 0.06
    assert abs(b[32, 40, 0] - a[32, 40, 0]) < 1e-3


@pytest.mark.parametrize("op", ["relief", "emboss", "foil", "spot_gloss", "relief_height"])
def test_empty_fields_are_errors_not_panics(op):
    empty = dd.Field(np.empty((3, 0), dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        if op == "relief_height":
            dd.relief_height(empty)
        elif op == "relief":
            ground(16, 16).relief(empty)
        else:
            getattr(ground(16, 16), op)(empty)


# --- medium ---------------------------------------------------------------------


def _oblique_wall(d):
    w, h = int(112 * d), int(100 * d)
    yy, xx = (np.mgrid[0:h, 0:w].astype(np.float32) + 0.5) / d
    hf = np.where((np.abs(xx - 10) < 1) & (np.abs(yy - (xx - 10) * 0.5 - 20) < 1.4), 8.0, 0.0).astype(np.float32)
    lay = ground(w, h, 0.5, density=d)
    lay.relief(dd.Field(hf, extent=(0, 0, 112, 100)), light_angle=math.atan2(-0.5, -1), light_elevation="5deg",
               shadow=1, shadow_softness=0, ambient=0.2, specular=0, occlusion=0)
    return lay.numpy()[..., 0]


def test_narrow_oblique_shadow_keeps_its_length_across_densities():
    lo = _oblique_wall(1)
    hi = _oblique_wall(2).reshape(100, 2, 112, 2).mean((1, 3))
    # The caster is 2 units wide; 40 units down its shadow it is still dark at both densities.
    assert lo[40, 50] < 0.46, lo[40, 50]
    assert abs(lo[40, 50] - hi[40, 50]) < 0.03, (lo[40, 50], hi[40, 50])
    # And the shadow is not smeared sideways: two units off its axis it is lit.
    assert lo[45, 46] > 0.49, lo[45, 46]


@dd.program(size=(320, 120), inch=100)
def _point_lit(p):
    p.background(128)
    h = np.zeros((120, 320), np.float32)
    h[50:70, 150:170] = 3
    p.relief(dd.Field(h, extent=(0, 0, 320, 120)), light_position=(160, 60, 40), shadow=0, occlusion=0, specular=0)


def test_positioned_light_keeps_flat_and_matches_in_a_region():
    full = dd.render(_point_lit, density=1, facts=False).numpy()
    assert abs(full[60, 225, 0] - 128 / 255) < 2e-3
    region_matches(_point_lit, (210, 45, 32, 30), 2e-3)


def test_emboss_reads_distance_beyond_the_layer():
    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32) + 0.5
    d = dd.Field(-(xx + 2), extent=(0, 0, 16, 16))
    out = ground(16, 16, 0.5).emboss(d, source="distance", width=8, depth=3, soften=0, burnish=0, sheen=0,
                                     shadow=0, occlusion=0, light_angle="180deg", light_elevation="30deg").numpy()
    assert out[8, 2, 0] > 0.53, out[8, :, 0]


def test_anisotropic_coverage_keeps_document_widths():
    cov = np.zeros((64, 64), np.float32)
    cov[16:48] = 1
    f = dd.Field(cov, extent=(0, 0, 64, 128))
    h = dd.relief_height(f, profile="chisel", width=8, depth=2)
    # The edge is at y = 32; a chisel 8 units wide reaches full height at y = 40.
    assert h.sample(32, 36) == pytest.approx(1.0, abs=0.08)
    assert h.sample(32, 41) > 1.9 and h.sample(32, 30) < 0.05


def test_foil_edges_composite_in_encoded_color():
    vals = []
    for c in (0.0, 0.5, 1.0):
        lay = ground(64, 32, 1.0)
        cov = np.full((32, 64), c, np.float32)
        lay.foil(dd.Field(cov, extent=(0, 0, 64, 32)), environment="dark", finish="mirror", texture=0, deboss=0)
        vals.append(lay.numpy()[8, 8, 0])
    mix = 0.5 * (vals[0] + vals[2])
    assert abs(vals[1] - mix) < 0.03, vals


def test_burnish_mixes_in_linear_light():
    a = np.ones((128, 128, 4), np.float32)
    a[:, :64, :3] = 0
    lay = dd.Layer.from_numpy(a)
    shape = dd.Field(np.ones((128, 128), np.float32), extent=(0, 0, 128, 128))
    out = lay.emboss(shape, depth=2, soften=0, burnish=1, strength=0, sheen=0, shadow=0, occlusion=0).numpy()
    # A linear-light blur of black and white is lighter than the encoded one.
    assert out[64, 63, 0] > 0.5, out[64, 60:68, 0]


def test_paper_tooth_does_not_relight_unstamped_paper():
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) + 0.5
    cov = ((xx > 40) & (xx < 70) & (yy > 40) & (yy < 70)).astype(np.float32)
    bumps = dd.Field(0.5 + 0.5 * np.sin(0.9 * xx) * np.sin(0.7 * yy), extent=(0, 0, 128, 128))
    shape = dd.Field(cov, extent=(0, 0, 128, 128))
    a = ground(128, 128, 0.5)
    b = ground(128, 128, 0.5)
    from doodla.sheets import call

    call("foil", a, shape=shape, deboss=0, texture=4, inch=500)
    call("foil", b, shape=shape, deboss=0, texture=4, height=bumps, inch=500)
    assert np.abs(a.numpy()[:20] - b.numpy()[:20]).max() < 2e-3


def test_growing_an_empty_shape_stays_flat():
    h = dd.relief_height(dd.Layer(16, 16), width=1, depth=3, offset=40)
    assert h.min_max() == (0.0, 0.0)


def test_nan_coverage_is_rejected():
    cov = np.ones((16, 16), np.float32)
    cov[8, 8] = np.nan
    f = dd.Field(cov, extent=(0, 0, 16, 16))
    for op in ("foil", "spot_gloss"):
        with pytest.raises(ValueError, match="NaN"):
            getattr(ground(16, 16), op)(f)


def test_huge_occlusion_radius_is_fast():
    import time

    lay = dd.Layer(0.125, 0.125, density=8)
    h = dd.Field(np.zeros((1, 1), np.float32), extent=(0, 0, 0.125, 0.125))
    t0 = time.perf_counter()
    lay.relief(h, occlusion_radius=100000)
    wide = ground(1000, 4, 0.5)
    hw = np.zeros((4, 1000), np.float32)
    hw[:, 500] = 1
    wide.relief(dd.Field(hw, extent=(0, 0, 1000, 4)), occlusion_radius=100000, shadow_softness=100000)
    assert time.perf_counter() - t0 < 2.0


# --- low ------------------------------------------------------------------------


def test_encoded_light_uses_encoded_light_colors():
    lay = ground(16, 16, 1.0)
    h = dd.Field(np.zeros((16, 16), np.float32), extent=(0, 0, 16, 16))
    out = lay.relief(h, light_color="#808080", ambient=0, specular=0, shadow=0, occlusion=0, keep_flat=False,
                     linear=False, light_elevation="90deg").numpy()
    assert abs(out[8, 8, 0] - 128 / 255) < 0.01, out[8, 8]


def test_press_ops_take_linear():
    lay = ground(16, 16).emboss(dd.Layer(16, 16), linear=False)
    assert lay is not None
