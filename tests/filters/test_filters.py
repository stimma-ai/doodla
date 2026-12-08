"""Behavior tests for the filters family: every op runs, neutral settings change
nothing, and the key promises of each kind of filter hold."""

import numpy as np
import pytest

import doodla as dd
from doodla import inputs

FILTERS = sorted(s["name"] for s in dd.ops() if s["family"] == "filters")

#: Arguments for ops whose defaults need help to run.
REQUIRED = {
    "gradient_map": {"colors": ["#102030", "#f0e0a0"]},
    "convolve": {"kernel": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]},
    "match_color": {"palette": ["#264653", "#e9c46a", "#e76f51"]},
    "lut": {"cube": "LUT_1D_SIZE 2\n0 0 0\n1 0.9 0.8\n"},
}


def scene(px=96):
    return inputs.scene(px, 200.0)


def shapes(px=96):
    return inputs.shapes(px, 200.0)


@pytest.mark.parametrize("op", FILTERS)
def test_every_filter_runs_and_is_deterministic(op):
    kw = REQUIRED.get(op, {})
    for base in (scene(), shapes()):
        a, b = base.copy(), base.copy()
        assert getattr(a, op)(**kw) is a
        getattr(b, op)(**kw)
        pa, pb = a.numpy(premultiplied=True), b.numpy(premultiplied=True)
        assert np.isfinite(pa).all(), op
        assert np.array_equal(pa, pb), op
        assert pa.shape == base.numpy().shape


@pytest.mark.parametrize(
    "op,kw",
    [
        ("levels", {}),
        ("curves", {"points": [(0, 0), (1, 1)]}),
        ("exposure", {"stops": 0}),
        ("brightness_contrast", {}),
        ("hue_saturation", {}),
        ("vibrance", {"strength": 0}),
        ("color_balance", {}),
        ("temperature", {"warmth": 0, "tint_shift": 0}),
        ("channel_mixer", {"linear": False}),
        ("blur", {"radius": 0}),
        ("sharpen", {"strength": 0}),
        ("grow", {"distance": 0}),
        ("dilate", {"radius": 0}),
    ],
)
def test_neutral_settings_change_nothing(op, kw):
    base = scene()
    out = getattr(base.copy(), op)(**kw)
    assert np.allclose(out.numpy(), base.numpy(), atol=2e-3), op


def test_curves_and_levels_shape_tones():
    g = inputs.gradients(64, 100.0)
    lifted = g.copy().curves(points=[(0, 0), (0.5, 0.7), (1, 1)]).numpy()
    base = g.numpy()
    mid = (base[..., 0] > 0.4) & (base[..., 0] < 0.6) & (np.abs(base[..., 0] - base[..., 1]) < 1e-3)
    assert (lifted[..., 0][mid] > base[..., 0][mid] + 0.1).all()
    lv = g.copy().levels(black=0.2, white=0.8).numpy()
    assert lv[..., :3].min() >= 0.0 and lv[..., :3].max() <= 1.0 + 1e-6


def test_hue_range_only_touches_that_hue():
    a = np.ones((8, 16, 4), np.float32)
    a[:, :8, :3] = (0.9, 0.1, 0.1)  # red
    a[:, 8:, :3] = (0.1, 0.2, 0.9)  # blue
    out = dd.Layer.from_numpy(a).hue_saturation(saturation=-1, colors="blues").numpy()
    assert np.allclose(out[:, :8], a[:, :8], atol=1e-4)
    blue = out[0, 12, :3]
    assert blue.max() - blue.min() < 0.02


def test_lut_reads_a_path(tmp_path):
    p = tmp_path / "warm.cube"
    p.write_text("LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 0.5\n1 0 0.5\n0 1 0.5\n1 1 0.5\n")
    out = scene().lut(str(p)).numpy()
    assert out[..., 2].max() <= 0.5 + 1e-5
    with pytest.raises(FileNotFoundError):
        scene().lut("missing.cube")
    with pytest.raises(ValueError, match="expected 8"):
        scene().lut("LUT_3D_SIZE 2\n0 0 0\n")


def test_grow_and_shrink_move_the_edge_by_the_distance():
    n, ss = 128, 8
    y, x = (np.mgrid[0 : n * ss, 0 : n * ss] + 0.5) / ss
    cov = (np.hypot(x - 64, y - 64) < 30).astype(np.float32).reshape(n, ss, n, ss).mean((1, 3))
    a = np.zeros((n, n, 4), np.float32)
    a[..., 0] = 1
    a[..., 3] = cov
    r = np.hypot(*(np.mgrid[0:n, 0:n][::-1] - 63.5))
    grown = dd.Layer.from_numpy(a).grow(distance=7.5).numpy()[..., 3]
    ideal = np.clip(37.5 - r + 0.5, 0, 1)
    band = (r > 33) & (r < 42)
    assert np.abs(grown - ideal)[band].mean() < 0.02
    shrunk = dd.Layer.from_numpy(a).shrink(distance=7.5).numpy()[..., 3]
    ideal = np.clip(22.5 - r + 0.5, 0, 1)
    band = (r > 18) & (r < 27)
    assert np.abs(shrunk - ideal)[band].mean() < 0.02
    # Grown pixels take the shape's color.
    assert np.allclose(dd.Layer.from_numpy(a).grow(distance=7.5).numpy()[64, 64 + 35, :3], (1, 0, 0), atol=1e-3)


def test_variable_blur_follows_the_field():
    base = scene()
    radii = np.zeros((96, 96), np.float32)
    radii[48:] = 8.0
    out = base.copy().blur(radius=dd.Field(radii, extent=base.extent)).numpy()
    ref = base.numpy()
    assert np.allclose(out[:40], ref[:40], atol=1e-5)
    full = base.copy().blur(radius=8).numpy()
    assert np.abs(out[60:] - full[60:]).mean() < 0.01


def test_lens_blur_spreads_a_point_into_a_disc():
    a = np.zeros((65, 65, 4), np.float32)
    a[..., 3] = 1
    a[32, 32, :3] = 1
    out = dd.Layer.from_numpy(a).lens_blur(radius=10, highlights=0, linear=False).numpy()
    lit = out[..., 0] > 0.5 / 314
    assert abs(lit.sum() - 314) < 30
    assert abs(out[..., 0].sum() - 1.0) < 0.02


def test_lens_blur_rim_curvature_and_cats_eye():
    a = np.zeros((96, 96, 4), np.float32)
    a[..., 3] = 1
    a[48, 48, :3] = 1
    a[14, 14, :3] = 1
    # Bright rim makes outer annulus brighter than center while preserving total mass.
    rimmed = dd.Layer.from_numpy(a).lens_blur(radius=12, rim=0.6, highlights=0, linear=False).numpy()[..., 0]
    assert rimmed[48, 48 + 11] > rimmed[48, 48] * 1.2
    # Curved 6-blade aperture sits between straight 6-blade and round disc.
    straight = dd.Layer.from_numpy(a).lens_blur(radius=12, blades=6, curvature=0.0, highlights=0, linear=False).numpy()
    curved = dd.Layer.from_numpy(a).lens_blur(radius=12, blades=6, curvature=0.5, highlights=0, linear=False).numpy()
    rnd = dd.Layer.from_numpy(a).lens_blur(radius=12, blades=6, curvature=1.0, highlights=0, linear=False).numpy()
    assert not np.allclose(straight, curved, atol=1e-4)
    assert not np.allclose(curved, rnd, atol=1e-4)
    # Cat's-eye clips the corner bokeh more than the center bokeh (smaller lit area in corner).
    cat = dd.Layer.from_numpy(a).lens_blur(radius=10, cats_eye=0.8, highlights=0, linear=False).numpy()[..., 0]
    center_lit = (cat[32:64, 32:64] > 0.5 / 314).sum()
    corner_lit = (cat[0:32, 0:32] > 0.5 / 314).sum()
    assert corner_lit < center_lit * 0.85


def test_denoise_lowers_noise_and_keeps_an_edge():
    a = np.ones((64, 64, 4), np.float32)
    a[:, :, :3] = 0.3
    a[:, 32:, :3] = 0.8
    clean = dd.Layer.from_numpy(a)
    noisy = clean.copy().add_noise(strength=0.05, seed=1)
    out = noisy.copy().denoise(strength=0.7).numpy()
    err_before = np.abs(noisy.numpy() - clean.numpy())[..., :3].mean()
    err_after = np.abs(out - clean.numpy())[..., :3].mean()
    assert err_after < 0.5 * err_before
    assert out[10, 28, 0] < 0.45 and out[10, 36, 0] > 0.65


def test_grain_is_resolution_independent():
    """The same document at two densities gets grain of the same physical size:
    after downsampling the fine render, its grain strength matches the coarse one."""
    def grain_std(px):
        layer = dd.Layer(100, 100, density=px / 100, background=(128, 128, 128))
        g = layer.grain(strength=0.5, size=2.0, seed=3).numpy()[..., 0]
        k = px // 64
        return g.reshape(64, k, 64, k).mean((1, 3)).std()

    lo, hi = grain_std(128), grain_std(512)
    assert abs(lo - hi) / lo < 0.2


def test_alpha_ops_keep_premultiplied_valid():
    for op, kw in [("feather", {"radius": 4}), ("defringe", {}), ("fill_transparent", {}),
                   ("threshold_alpha", {}), ("invert_alpha", {}), ("alpha_from_luminance", {"invert": True})]:
        p = getattr(shapes().copy(), op)(**kw).numpy(premultiplied=True)
        assert (p[..., 3] >= -1e-6).all() and (p[..., 3] <= 1 + 1e-6).all(), op
        assert (p[..., :3] <= p[..., 3:4] + 1e-4).all(), op


def test_defringe_cleans_thin_strokes_and_translucent_shapes():
    # Thin 2px dark stroke + 80% translucent teal box separated by transparency, both fringed green.
    n = 64
    base = np.zeros((n, n, 4), np.float32)
    # 2px vertical stroke with antialiased 1px flanks
    base[8:56, 14, :3] = (0.1, 0.1, 0.25)
    base[8:56, 14, 3] = 0.4
    base[8:56, 15:17, :3] = (0.1, 0.1, 0.25)
    base[8:56, 15:17, 3] = 1.0
    base[8:56, 17, :3] = (0.1, 0.1, 0.25)
    base[8:56, 17, 3] = 0.4
    # Uniform 80% translucent box
    base[12:52, 32:54, :3] = (0.15, 0.55, 0.55)
    base[12:52, 32:54, 3] = 0.8
    # Green fringe on partial-alpha and outer border pixels
    fr = base.copy()
    gy, gx = np.gradient(base[..., 3])
    edge = np.clip(np.hypot(gx, gy) * 2.5, 0, 1)[..., None]
    green = np.array([0.1, 0.95, 0.2], np.float32)
    fr[..., :3] = fr[..., :3] * (1 - 0.85 * edge) + green * 0.85 * edge
    # Clean core inside the 2px stroke at the bottom junction (a 4px base serif)
    fr[50:56, 13:19, :3] = (0.1, 0.1, 0.25)
    fr[50:56, 13:19, 3] = 1.0
    base[50:56, 13:19, :3] = (0.1, 0.1, 0.25)
    base[50:56, 13:19, 3] = 1.0

    out = dd.Layer.from_numpy(fr, density=1.0).defringe(width=1.5).numpy()
    # Antialiased flanks of the 2px stroke should lose their green spill.
    flank_before = np.abs(fr[20:40, 14, 1] - base[20:40, 14, 1]).mean()
    flank_after = np.abs(out[20:40, 14, 1] - base[20:40, 14, 1]).mean()
    assert flank_after < 0.2 * flank_before
    # Translucent 80% box border should lose its green spill.
    box_before = np.abs(fr[12, 34:52, 1] - base[12, 34:52, 1]).mean()
    box_after = np.abs(out[12, 34:52, 1] - base[12, 34:52, 1]).mean()
    assert box_after < 0.2 * box_before


def test_errors_are_specific():
    with pytest.raises(ValueError, match="odd"):
        scene().convolve(kernel=[[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="at least two"):
        scene().gradient_map(colors=["red"])
    with pytest.raises(ValueError, match="takes 3 numbers"):
        scene().color_balance(shadows=(0.1, 0.2))
    with pytest.raises(ValueError, match="reference image or a palette"):
        scene().match_color()


def test_every_filter_is_independent_of_thread_count(deterministic):
    deterministic(
        """
        import numpy as np
        import doodla as dd
        from doodla import inputs
        extra = {
            "gradient_map": {"colors": ["#102030", "#f0e0a0"]},
            "convolve": {"kernel": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]},
            "match_color": {"palette": ["#264653", "#e9c46a", "#e76f51"]},
            "lut": {"cube": "LUT_1D_SIZE 2\\n0 0 0\\n1 0.9 0.8\\n"},
        }
        names = sorted(s["name"] for s in dd.ops() if s["family"] == "filters")
        tiles = []
        for base in (inputs.scene(160, 300.0), inputs.shapes(160, 300.0)):
            for n in names:
                l = base.copy()
                getattr(l, n)(**extra.get(n, {}))
                tiles.append(l.numpy(premultiplied=True))
        img = dd.Layer.from_numpy(np.concatenate(tiles, 0), premultiplied=True)
        """
    )


@pytest.mark.parametrize(
    "name,op,kw",
    [
        ("filters-lens-blur", "lens_blur", {"radius": 6, "blades": 6}),
        ("filters-grain", "grain", {"strength": 0.6, "size": 1.5, "chroma": 0.5, "seed": 2}),
        ("filters-curves", "curves", {"points": [(0, 0.05), (0.3, 0.2), (0.7, 0.85), (1, 0.95)]}),
        ("filters-surface-blur", "surface_blur", {"radius": 4}),
        ("filters-grow", "grow", {"distance": 4}),
    ],
)
def test_goldens(golden, name, op, kw):
    base = shapes() if op == "grow" else scene()
    golden(getattr(base.copy(), op)(**kw), name)
