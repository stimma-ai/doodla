"""Geological stone marble (`marble_stone`): varieties, finishes, controls, tiling,
preview fidelity, region rendering, determinism, and error handling."""

import numpy as np
import pytest

import doodla as dd
from conftest import assert_deterministic

VARIETIES = [
    c
    for s in dd.ops()
    if s["name"] == "marble_stone"
    for p in s["params"]
    if p["name"] == "variety"
    for c in p["choices"]
]
INCH = 100.0


def slab(inches=10.0, px=160):
    return dd.Layer(inches * INCH, inches * INCH, density=px / (inches * INCH))


def test_all_six_varieties_are_registered():
    expected = {"carrara", "calacatta", "calacatta_gold", "nero_marquina", "verde_alpi", "emperador"}
    assert set(VARIETIES) == expected


@pytest.mark.parametrize("variety", VARIETIES)
def test_every_variety_renders_opaque_finite_veined_stone(variety):
    a = slab().marble_stone(variety=variety, _inch=INCH, _seed=5).numpy()
    assert np.isfinite(a).all()
    assert a[..., 3].min() > 0.999
    # Every stone slab has genuine veining and tonal variation, never flat.
    luma = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    assert luma.std() > 0.025, (variety, float(luma.std()))


def test_variety_palettes_are_geologically_distinct():
    renders = {v: slab(px=128).marble_stone(variety=v, _inch=INCH, _seed=5).numpy() for v in VARIETIES}
    rgb = {v: a[..., :3] for v, a in renders.items()}
    mean = {v: c.mean(axis=(0, 1)) for v, c in rgb.items()}

    # Light marbles: carrara, calacatta, calacatta_gold
    for v in ("carrara", "calacatta", "calacatta_gold"):
        assert mean[v].mean() > 0.72, (v, mean[v])
    # Carrara is cooler (bluer) than warm alabaster Calacatta
    assert (mean["carrara"][2] - mean["carrara"][0]) > (mean["calacatta"][2] - mean["calacatta"][0])
    # Calacatta Gold has warmer honey-gold chroma than Calacatta
    gold_warm = (rgb["calacatta_gold"][..., 0] - rgb["calacatta_gold"][..., 2]).max()
    cal_warm = (rgb["calacatta"][..., 0] - rgb["calacatta"][..., 2]).max()
    assert gold_warm > cal_warm + 0.05, (gold_warm, cal_warm)

    # Dark marbles: nero_marquina (jet black), verde_alpi (deep green), emperador (warm espresso)
    assert mean["nero_marquina"].mean() < 0.22, mean["nero_marquina"]
    assert np.median(rgb["nero_marquina"]) < 0.16
    assert rgb["nero_marquina"].max() > 0.55, "nero_marquina should contain bright white calcite veins"
    assert mean["verde_alpi"][1] > mean["verde_alpi"][0] + 0.04 and mean["verde_alpi"][1] > mean["verde_alpi"][2] + 0.03
    assert mean["emperador"][0] > mean["emperador"][1] > mean["emperador"][2]
    assert mean["emperador"].mean() < 0.35


@pytest.mark.parametrize("variety", ["calacatta_gold", "nero_marquina", "verde_alpi"])
def test_polished_and_honed_finishes_differ(variety):
    pol = slab(px=128).marble_stone(variety=variety, finish="polished", _inch=INCH, _seed=5).numpy()
    hon = slab(px=128).marble_stone(variety=variety, finish="honed", _inch=INCH, _seed=5).numpy()
    diff = np.abs(pol[..., :3] - hon[..., :3]).mean()
    assert diff > 0.008, (variety, diff)


def test_controls_affect_output():
    base = slab(px=128).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=4).numpy()

    # Scale, angle, vein_density, vein_contrast, light, and light_angle all have clear effects at slab view.
    for kw in (
        {"scale": 2.0},
        {"angle": "30deg"},
        {"vein_density": 0.0},
        {"vein_density": 2.2},
        {"vein_contrast": 0.3},
        {"light_strength": 0.0},
        {"light_angle": "180deg"},
    ):
        alt = slab(px=128).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=4, **kw).numpy()
        assert np.abs(base[..., :3] - alt[..., :3]).mean() > 0.003, kw

    # Micro-crystalline grain is band-limited at slab scale and clearly visible in macro close-ups.
    macro_smooth = slab(inches=2.0, px=128).marble_stone(variety="calacatta_gold", grain=0.0, _inch=INCH, _seed=4).numpy()
    macro_grainy = slab(inches=2.0, px=128).marble_stone(variety="calacatta_gold", grain=2.5, _inch=INCH, _seed=4).numpy()
    assert np.abs(macro_smooth[..., :3] - macro_grainy[..., :3]).mean() > 0.004

    # Zero vein density leaves calm cloudy stone with much lower contrast than heavy veining.
    calm = slab(px=128).marble_stone(variety="calacatta_gold", vein_density=0.0, _inch=INCH, _seed=4).numpy()
    heavy = slab(px=128).marble_stone(variety="calacatta_gold", vein_density=2.2, _inch=INCH, _seed=4).numpy()
    assert heavy[..., :3].std() > calm[..., :3].std() * 1.8

    # Custom color overrides re-tint the matrix and veins.
    rose = slab(px=128).marble_stone(
        variety="calacatta_gold",
        base="#f2d6d8",
        vein="#6b2e3d",
        accent="#d49b3a",
        _inch=INCH,
        _seed=4,
    ).numpy()
    assert rose[..., 0].mean() > rose[..., 1].mean() + 0.05


@pytest.mark.parametrize("variety", ["calacatta_gold", "nero_marquina", "verde_alpi", "emperador"])
def test_tile_mode_wraps_seamlessly(variety):
    a = slab(inches=10.0, px=192).marble_stone(variety=variety, tile=True, _inch=INCH, _seed=7).numpy()[..., :3]
    interior_x = np.abs(a[:, 1:] - a[:, :-1]).mean()
    interior_y = np.abs(a[1:, :] - a[:-1, :]).mean()
    seam_x = np.abs(a[:, 0] - a[:, -1]).mean()
    seam_y = np.abs(a[0, :] - a[-1, :]).mean()
    # Seam difference must match natural adjacent-pixel variation (no visible discontinuity).
    assert seam_x < max(interior_x * 2.2, 0.025), (variety, seam_x, interior_x)
    assert seam_y < max(interior_y * 2.2, 0.025), (variety, seam_y, interior_y)


def test_amount_mask_and_camel_case():
    bg = np.zeros((96, 96, 4), dtype=np.float32)
    bg[..., :] = [0.1, 0.2, 0.8, 1.0]
    half = dd.Layer.from_numpy(bg.copy(), density=1.0).marble_stone(
        variety="carrara", amount=0.5, _inch=12.0, _seed=3
    ).numpy()
    full = dd.Layer.from_numpy(bg.copy(), density=1.0).marble_stone(
        variety="carrara", amount=1.0, _inch=12.0, _seed=3
    ).numpy()
    assert np.allclose(half[..., :3], 0.5 * bg[..., :3] + 0.5 * full[..., :3], atol=1e-4)

    mask_arr = np.zeros((96, 96), dtype=np.float32)
    mask_arr[:, :48] = 1.0
    mask = dd.Field(mask_arr)
    masked = dd.Layer.from_numpy(bg.copy(), density=1.0).marble_stone(
        variety="carrara", mask=mask, _inch=12.0, _seed=3
    ).numpy()
    assert np.allclose(masked[:, :48], full[:, :48], atol=1e-4)
    assert np.allclose(masked[:, 48:], bg[:, 48:], atol=1e-4)

    snake = slab(px=96).marble_stone(variety="verde_alpi", _inch=INCH, _seed=6).numpy()
    camel = slab(px=96).marbleStone(variety="verde_alpi", _inch=INCH, _seed=6).numpy()
    assert np.array_equal(snake, camel)


def test_determinism_and_preview_fidelity():
    lo = slab(inches=8.0, px=96).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=5).numpy()
    again = slab(inches=8.0, px=96).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=5).numpy()
    assert np.array_equal(lo, again)

    other = slab(inches=8.0, px=96).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=6).numpy()
    assert np.abs(lo - other).mean() > 0.02

    # A 4x denser render, box-filtered down, matches the preview closely.
    hi = slab(inches=8.0, px=384).marble_stone(variety="calacatta_gold", _inch=INCH, _seed=5).numpy()
    down = hi.reshape(96, 4, 96, 4, 4).mean(axis=(1, 3))
    assert np.abs(down - lo).mean() < 0.045

    assert_deterministic(
        """
        import doodla as dd
        img = dd.Layer(800, 800, density=0.16)
        img.marble_stone(variety="verde_alpi", _inch=100.0, _seed=4)
        """
    )


def _region_matches(prog, region, density=1.0, tol=1e-5):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y, w, h = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol, rtol=0)
    assert part.timings.get("region_passes", 1) == 1


@pytest.mark.parametrize("variety,finish,tile", [
    ("calacatta_gold", "polished", False),
    ("verde_alpi", "honed", False),
    ("nero_marquina", "polished", True),
])
def test_region_render_matches_full_render(variety, finish, tile):
    @dd.program(size=(300, 220), inch=40)
    def prog(p, seed: int = 5):
        p.marble_stone(variety=variety, finish=finish, tile=tile)

    _region_matches(prog, (120, 60, 48, 36), density=1.3)
    _region_matches(prog, (0, 0, 32, 32), density=1.3)


def test_errors_are_helpful():
    with pytest.raises(ValueError, match="Did you mean 'calacatta_gold'"):
        slab(px=32).marble_stone(variety="calacata_gold")
    with pytest.raises(ValueError, match="Did you mean 'polished'"):
        slab(px=32).marble_stone(finish="polishd")
    with pytest.raises(ValueError):
        slab(px=32).marble_stone(scale=0.0)
    with pytest.raises(ValueError, match="between"):
        slab(px=32).marble_stone(angle=1e40)
    with pytest.raises(TypeError, match="Did you mean 'vein_density'"):
        slab(px=32).marble_stone(vein_densiy=1.0)
