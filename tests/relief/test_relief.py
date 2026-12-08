import inspect

import numpy as np
import pytest

import doodla as dd


def disc_layer(n=96, r=0.3, density=1.0):
    """An antialiased white disc on transparent, n x n pixels."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    d = np.hypot(xx - n / 2, yy - n / 2)
    a = np.clip(n * r - d + 0.5, 0, 1)
    rgba = np.zeros((n, n, 4), np.float32)
    rgba[..., :3] = 1
    rgba[..., 3] = a
    return dd.Layer.from_numpy(rgba, density=density)


def paper(n=96, density=1.0, color=(0.93, 0.91, 0.86)):
    a = np.ones((n, n, 4), np.float32)
    a[..., :3] = color
    return dd.Layer.from_numpy(a, density=density)


def test_relief_height_profiles_and_units():
    shape = disc_layer()
    h = dd.relief_height(shape, profile="round", width=6, depth=2)
    assert isinstance(h, dd.Field)
    lo, hi = h.min_max()
    assert abs(hi - 2) < 0.01 and abs(lo) < 1e-3
    down = dd.relief_height(shape, depth="-1.5px", width=6)
    assert abs(down.min_max()[0] + 1.5) < 0.01
    with pytest.raises(ValueError, match="Did you mean 'round'"):
        dd.relief_height(shape, profile="rund")


def test_relief_keeps_flat_and_lights_slopes():
    shape = disc_layer()
    h = dd.relief_height(shape, profile="flat", width=10, depth=6)
    layer = paper()
    out = layer.relief(h, light_angle="-135deg", light_elevation="30deg")
    assert out is layer
    px = layer.numpy()
    assert np.allclose(px[2, 2, :3], (0.93, 0.91, 0.86), atol=2e-3)
    # The slope facing the light (upper left of the disc) is lighter than the far one.
    c = 48
    r = int(96 * 0.3) - 4
    k = int(r / 1.414)
    assert px[c - k, c - k, 0] > px[c + k, c + k, 0] + 0.1


def test_emboss_and_deboss_mirror_each_other():
    shape = disc_layer()
    up = paper().emboss(shape, depth=3, width=8)
    down = paper().deboss(shape, depth=3, width=8)
    a, b = up.numpy(), down.numpy()
    c, k = 48, 16
    # Embossed: the upper-left shoulder catches light; debossed: it falls in shade.
    assert a[c - k, c - k, 0] > a[c + k, c + k, 0]
    assert b[c - k, c - k, 0] < b[c + k, c + k, 0]


def test_foil_reads_as_metal():
    shape = disc_layer(128)
    gold = paper(128).foil(shape, metal="gold")
    silver = paper(128).foil(shape, metal="silver")
    g, s = gold.numpy(), silver.numpy()
    inside = np.s_[48:80, 48:80]
    gm, sm = g[inside][..., :3].mean((0, 1)), s[inside][..., :3].mean((0, 1))
    assert gm[0] > gm[2] + 0.15, gm  # warm
    assert abs(sm[0] - sm[2]) < 0.08, sm  # neutral
    # A reflection, not a flat fill: real variation across the stamp.
    assert g[inside][..., 1].std() > 0.03
    assert np.allclose(g[2, 2, :3], (0.93, 0.91, 0.86), atol=0.01)
    colored = paper(128).foil(shape, color="#2050c0", finish="satin")
    cm = colored.numpy()[inside][..., :3].mean((0, 1))
    assert cm[2] > cm[0] + 0.1, cm


def test_foil_wear_removes_foil_at_edges():
    shape = disc_layer(128)
    clean = paper(128).foil(shape, wear=0.0, seed=3).numpy()
    worn = paper(128).foil(shape, wear=1.0, seed=3).numpy()
    ring = np.zeros((128, 128), bool)
    yy, xx = np.mgrid[0:128, 0:128] + 0.5
    d = np.hypot(xx - 64, yy - 64)
    ring[(d > 128 * 0.3 - 3) & (d < 128 * 0.3 - 0.5)] = True
    diff = np.abs(clean[ring][:, :3] - worn[ring][:, :3]).mean()
    assert diff > 0.05, diff


def test_spot_gloss_changes_only_its_shape():
    shape = disc_layer()
    base = paper(color=(0.8, 0.2, 0.2))
    before = base.numpy().copy()
    base.spot_gloss(shape)
    after = base.numpy()
    assert np.allclose(before[2, 2], after[2, 2], atol=2e-3)
    assert np.abs(before[48, 48] - after[48, 48]).max() > 0.01


def test_generated_surface_and_errors():
    sig = inspect.signature(dd.Layer.foil)
    assert list(sig.parameters)[:3] == ["self", "shape", "metal"]
    assert "Foil stamping" in dd.Layer.foil.__doc__
    with pytest.raises(ValueError, match="Did you mean 'silver'"):
        paper().foil(disc_layer(), metal="silvr")
    with pytest.raises(TypeError, match="light_position"):
        paper().emboss(disc_layer(), light_position=(1,))


def test_deterministic_across_runs():
    shape = disc_layer(128)
    a = paper(128).foil(shape, wear=0.6, seed=9).numpy()
    b = paper(128).foil(shape, wear=0.6, seed=9).numpy()
    assert np.array_equal(a, b)


def test_resolution_independent():
    """A 2x density render, downsampled, matches the 1x render."""
    lo = paper(64, density=1.0).emboss(disc_layer(64, density=1.0), depth=2, width=5).numpy()
    hi = paper(128, density=2.0).emboss(disc_layer(128, density=2.0), depth=2, width=5).numpy()
    hi_down = hi.reshape(64, 2, 64, 2, 4).mean((1, 3))
    assert np.abs(lo - hi_down).mean() < 0.01


def test_distance_fields_raise_the_inside():
    """Signed distance follows the library convention: negative inside."""
    shape = disc_layer()
    from_alpha = dd.relief_height(shape, profile="round", width=6, depth=2)
    sd = dd.distance(shape, signed=True, like=shape)
    from_sd = dd.relief_height(sd, profile="round", width=6, depth=2)
    a, b = from_alpha.numpy(), from_sd.numpy()
    assert b[48, 48] > 1.9 and abs(b[2, 2]) < 1e-3
    assert np.abs(a - b).mean() < 0.05


def test_foil_follows_the_paper_tooth():
    shape = disc_layer(128)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    bumps = dd.Field(0.5 + 0.5 * np.sin(xx * 0.9) * np.sin(yy * 0.7), extent=(0, 0, 128, 128))
    flat = paper(128).foil(shape, seed=2).numpy()
    rough = paper(128).foil(shape, seed=2, height=bumps).numpy()
    inside = np.s_[52:76, 52:76]
    assert np.abs(rough[inside] - flat[inside]).mean() > 0.02
    assert np.allclose(rough[2, 2], flat[2, 2], atol=1e-3)


def test_colored_light_keeps_flat_color():
    h = dd.relief_height(disc_layer(), profile="round", width=6, depth=3)
    layer = paper().relief(h, light_color="#ffb070", ambient_color="#6080d0")
    assert np.allclose(layer.numpy()[2, 2, :3], (0.93, 0.91, 0.86), atol=3e-3)


def test_thin_blind_emboss_and_deboss_legible_on_pure_white():
    """Thin strokes on pure white stock read clearly via shadow and shoulder without making broad shapes heavy."""
    n = 160
    cov = np.zeros((n, n), np.float32)
    # Broad square on the left, hairline 2px vertical stroke on the right.
    cov[40:120, 20:80] = 1.0
    cov[40:120, 124:126] = 1.0
    shape = dd.Field(cov, extent=(0, 0, n, n))
    for op in ("emboss", "deboss"):
        lay = paper(n, color=(1.0, 1.0, 1.0))
        getattr(lay, op)(shape, depth=2.0, width=8.0)
        rgb = lay.numpy()[..., :3]
        # Background untouched pure white.
        assert np.allclose(rgb[4, 4], (1.0, 1.0, 1.0), atol=2e-3)
        # Thin stroke produces clear dark shadow contrast (not washed out to white).
        strip = rgb[60:100, 118:134].mean(-1)
        assert strip.min() < 0.90, (op, strip.min())
        # Broad interior flat stays near paper white (not darkened/heavy).
        assert rgb[80, 50].mean() > 0.96, (op, rgb[80, 50])


def test_matte_and_satin_foils_are_distinct_and_pick_up_grain():
    shape = disc_layer(160)
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    grain = dd.Field(0.5 + 0.45 * np.sin(xx * 0.45) * np.sin(yy * 0.35), extent=(0, 0, 160, 160))
    inside = np.s_[56:104, 56:104, :3]

    matte_flat = paper(160, color=(0.12, 0.18, 0.16)).foil(shape, metal="gold", finish="matte", seed=4).numpy()
    matte_grain = (
        paper(160, color=(0.12, 0.18, 0.16)).foil(shape, metal="gold", finish="matte", height=grain, seed=4).numpy()
    )
    satin = paper(160, color=(0.12, 0.18, 0.16)).foil(shape, metal="gold", finish="satin", height=grain, seed=4).numpy()
    bright = paper(160, color=(0.12, 0.18, 0.16)).foil(shape, metal="gold", finish="bright", height=grain, seed=4).numpy()

    # Matte picks up paper grain noticeably and has a soft directional sheen (not a flat fill).
    assert np.abs(matte_grain[inside] - matte_flat[inside]).mean() > 0.008
    assert matte_grain[inside].std() > 0.02
    # Satin has stronger highlight contrast than matte, and bright has stronger specular punch than satin.
    assert satin[inside].std() > matte_grain[inside].std()
    assert bright[inside].std() > satin[inside].std()


def test_foil_wear_favors_high_paper_grain():
    shape = disc_layer(160)
    # Left half low paper height (valley), right half high paper height (ridge).
    heights = np.full((160, 160), 0.2, np.float32)
    heights[:, 80:] = 0.85
    grain = dd.Field(heights, extent=(0, 0, 160, 160))
    bg = (0.12, 0.16, 0.24)
    clean = paper(160, color=bg).foil(shape, metal="gold", wear=0.0, height=grain, seed=7).numpy()
    worn = paper(160, color=bg).foil(shape, metal="gold", wear=0.65, height=grain, seed=7).numpy()
    low_diff = np.abs(clean[60:100, 48:76, :3] - worn[60:100, 48:76, :3]).mean()
    high_diff = np.abs(clean[60:100, 84:112, :3] - worn[60:100, 84:112, :3]).mean()
    assert high_diff > low_diff * 1.5, (low_diff, high_diff)


def test_colored_foil_ring_leaves_interior_paper_intact():
    """Stamped colored foil on light textured stock must not bleach or re-light the paper inside a ring."""
    n = 160
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    r = np.hypot(xx - n / 2, yy - n / 2)
    ring = np.clip(1.0 - np.abs(r - 48.0) / 5.0, 0.0, 1.0)
    grain = dd.Field(0.5 + 0.4 * np.sin(xx * 0.5) * np.cos(yy * 0.5), extent=(0, 0, n, n))
    base = paper(n, color=(0.94, 0.91, 0.84))
    before = base.numpy().copy()
    base.foil(dd.Field(ring, extent=(0, 0, n, n)), color="#2050c0", height=grain)
    after = base.numpy()
    # Center of the ring (far from the foil edge) must remain exact untouched paper.
    center = np.s_[64:96, 64:96, :3]
    assert np.allclose(before[center], after[center], atol=2e-3)


def test_thread_count_determinism():
    """Single-threaded and multi-threaded renders match across all relief ops."""
    import os
    import subprocess
    import sys

    code = (
        "import numpy as np, doodla as dd; "
        "yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) + 0.5; "
        "a = np.clip(38.0 - np.hypot(xx - 64, yy - 64) + 0.5, 0, 1); "
        "f = dd.Field(a, extent=(0, 0, 128, 128)); "
        "g = dd.Field(0.5 + 0.3 * np.sin(xx * 0.4), extent=(0, 0, 128, 128)); "
        "base = np.ones((128, 128, 4), np.float32); base[..., :3] = (0.92, 0.90, 0.85); "
        "l1 = dd.Layer.from_numpy(base.copy()).emboss(f, depth=2, width=6); "
        "l2 = dd.Layer.from_numpy(base.copy()).foil(f, metal='gold', finish='satin', wear=0.4, height=g, seed=5); "
        "out = np.concatenate([l1.numpy().ravel(), l2.numpy().ravel()]); "
        "print(f'{out.sum():.6f},{np.abs(np.diff(out)).sum():.6f}')"
    )
    env1 = {**os.environ, "RAYON_NUM_THREADS": "1"}
    envn = {**os.environ, "RAYON_NUM_THREADS": "8"}
    r1 = subprocess.check_output([sys.executable, "-c", code], env=env1, text=True).strip()
    rn = subprocess.check_output([sys.executable, "-c", code], env=envn, text=True).strip()
    assert r1 == rn, (r1, rn)
