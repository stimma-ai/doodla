import numpy as np
import pytest

import doodla as dd
from conftest import assert_deterministic, assert_golden


def ground(n=96, density=1.0):
    """A colorful test picture: hue across, brightness down, a few hard edges."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    a = np.ones((n, n, 4), np.float32)
    a[..., 0] = 0.5 + 0.5 * np.sin(6.0 * xx)
    a[..., 1] = yy
    a[..., 2] = ((xx * 8).astype(int) % 2) * 0.8 + 0.1
    return dd.Layer.from_numpy(a, density=density)


def horizontal_bands(n=96):
    yy = np.mgrid[0:n, 0:n][0].astype(np.float32)
    a = np.ones((n, n, 4), np.float32)
    v = ((yy // 8) % 2) * 0.8 + 0.1
    a[..., 0] = a[..., 1] = a[..., 2] = v
    return dd.Layer.from_numpy(a)


OPS = [
    ("glass", {}),
    ("glass", {"surface": "frosted"}),
    ("glass", {"surface": "blocks", "scale": 30}),
    ("glass_panel", {"rect": (10, 20, 70, 50)}),
    ("glass_shape", {"shape": None}),
    ("magnifier", {"radius": 25, "rim": 3}),
    ("wet_glass", {"drop_radius": 6}),
    ("water", {"points": [(48, 48)]}),
    ("heat_haze", {"strength": 3}),
]


@pytest.mark.parametrize("op,kw", OPS)
def test_every_op_changes_the_layer_and_stays_finite(op, kw):
    layer = ground()
    if "shape" in kw:
        kw = {"shape": dd.text_field("A", x=48, y=70, font_size=80, align="center", like=layer)}
    before = layer.numpy()
    out = getattr(layer, op)(**kw)
    assert out is layer
    px = layer.numpy()
    assert np.isfinite(px).all()
    assert np.abs(px - before).mean() > 1e-3
    assert px[..., 3].min() > 0.99


def test_flat_clear_glass_without_reflection_keeps_the_picture():
    layer = ground()
    before = layer.numpy()
    layer.glass(surface="clear", reflection=0, frost=0)
    # Only the few percent a glass surface reflects away is lost.
    assert np.abs(layer.numpy() - before)[..., :3].max() < 0.06


def test_vertical_reeds_only_bend_sideways():
    layer = horizontal_bands()
    layer.glass(surface="reeded", scale=12, irregularity=0, reflection=0, edges=0, dispersion=0)
    px = layer.numpy()[..., 0]
    # Bands run across, so a sideways shift leaves every row as it was.
    assert px.std(axis=1).max() < 0.02
    across = horizontal_bands()
    across.glass(surface="reeded", angle="90deg", scale=12, irregularity=0, reflection=0, edges=0, dispersion=0)
    assert np.abs(across.numpy() - horizontal_bands().numpy()).max() > 0.2


def test_frost_blurs_and_a_field_frosts_only_some_places():
    n = 96
    a = np.ones((n, n, 4), np.float32)
    a[..., :3] = (((np.arange(n) // 3) % 2) * 0.8 + 0.1)[None, :, None]
    layer = dd.Layer.from_numpy(a)
    frosted = layer.copy().glass(surface="clear", frost=4, reflection=0)
    assert frosted.numpy()[..., 0].std() < 0.5 * layer.numpy()[..., 0].std()
    ramp = dd.ramp(like=layer, angle=0.0)
    half = layer.copy().glass(surface="clear", frost=ramp * 6.0, reflection=0)
    px = half.numpy()[..., 0]
    assert px[:, :20].std() > 2 * px[:, -20:].std()


def test_magnifier_enlarges_a_dot():
    n = 96
    a = np.ones((n, n, 4), np.float32)
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    a[np.hypot(xx - 48, yy - 48) < 6, :3] = 0.0
    layer = dd.Layer.from_numpy(a)
    area = (layer.numpy()[..., 0] < 0.5).sum()
    layer.magnifier(center=(48, 48), radius=40, power=2, reflection=0, dispersion=0, shadow=0)
    big = (layer.numpy()[..., 0] < 0.5).sum()
    assert 3.0 < big / area < 5.5


def test_water_caustics_focus_light_but_keep_its_mean():
    layer = dd.Layer(200.0, 200.0, density=1.0, background="#808080")
    plain = layer.copy().water(caustics=0, reflection=0, glints=0, tint_color="white", murk=0, waves=1.0)
    lit = layer.copy().water(caustics=1, reflection=0, glints=0, tint_color="white", murk=0, waves=1.0)
    a, b = plain.numpy()[..., 0], lit.numpy()[..., 0]
    assert b.max() > a.max() + 0.1
    assert abs(b.mean() - a.mean()) < 0.08


def test_time_moves_drops_water_and_haze():
    for op, kw in (("wet_glass", {"drop_radius": 6, "trails": 1.0}), ("water", {}), ("heat_haze", {"strength": 3})):
        a = getattr(ground(), op)(t=0.0, **kw).numpy()
        b = getattr(ground(), op)(t=1.0, **kw).numpy()
        assert np.abs(a - b).max() > 0.05, op


def test_glass_surface_is_a_height_field_in_document_units():
    layer = dd.Layer(100.0, 50.0, density=2.0)
    h = dd.glass_surface(surface="reeded", scale=10, depth=1.0, irregularity=0, like=layer)
    assert isinstance(h, dd.Field)
    lo, hi = h.min_max()
    # A half-cylinder reed of pitch 10 stands 5 units tall.
    assert abs(hi - 5.0) < 0.15 and lo > -0.01
    through = ground().glass(height=h)
    assert np.isfinite(through.numpy()).all()


def test_glass_shape_takes_coverage_or_distance():
    layer = ground()
    cov = dd.text_field("O", x=48, y=72, font_size=90, align="center", like=layer)
    dist = dd.text_field("O", x=48, y=72, font_size=90, align="center", like=layer, kind="distance")
    a = ground().glass_shape(cov, caustics=0).numpy()
    b = ground().glass_shape(dist, caustics=0).numpy()
    assert np.abs(a - b).mean() < 0.02


def test_unknown_surface_suggests_a_name():
    with pytest.raises(ValueError, match="hammered"):
        ground().glass(surface="hamered")


def test_deterministic_across_thread_counts():
    assert_deterministic(
        """
        import numpy as np, doodla as dd
        img = dd.Layer(240.0, 240.0, density=1.0, background="#5a7fb0")
        img.text("Wet", 120, 140, font_size=110, align="center", fill="#f3c04a")
        img.wet_glass(drop_radius=8, trails=0.8)
        img.water(points=[(60, 60)])
        img.glass(surface="hammered", caustics=0.5)
        img.glass_shape(dd.text_field("A", x=120, y=170, font_size=150, align="center", like=img))
        """
    )


def test_golden_reeded_and_wet():
    # Pin noise-free analytical inputs (irregularity=0, fog=0, trails=0) so goldens
    # test the optics, refraction, dispersion, and drop-cap shading without depending
    # on core noise internals.
    layer = ground(128)
    layer.glass(surface="reeded", scale=16, irregularity=0)
    assert_golden(layer, "glass-reeded", tol=4.0 / 255, mean_tol=0.5 / 255)
    wet = ground(128).wet_glass(drop_radius=7, fog=0, trails=0, seed=3)
    assert_golden(wet, "glass-wet", tol=4.0 / 255, mean_tol=0.5 / 255)


@pytest.mark.parametrize("surface", ["reeded", "dimpled", "hammered", "pebbled", "prism"])
def test_textured_glass_stays_luminous_without_black_bars(surface):
    """Textured glass bends and smears light instead of laying dark bars or blobs over a picture."""
    n = 128
    base = np.full((n, n, 4), 0.72, np.float32)
    base[..., 3] = 1.0
    layer = dd.Layer.from_numpy(base)
    layer.glass(surface=surface, scale=18)
    rgb = layer.numpy()[..., :3]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    assert lum.mean() > 0.60, f"{surface}: too dark on average ({lum.mean():.3f})"
    assert np.percentile(lum, 1) > 0.45, f"{surface}: dark bars/blobs (p1={np.percentile(lum, 1):.3f})"


def test_pool_caustics_form_sharp_bright_lines_between_dimmer_cells():
    """Pool caustics focus sunlight into thin sharp bright filaments with softer dimmer cells between."""
    layer = dd.Layer(256.0, 256.0, density=1.0, background="#808080")
    plain = layer.copy().water(caustics=0, reflection=0, glints=0, tint_color="white", murk=0, waves=0.55)
    lit = layer.copy().water(caustics=1.0, reflection=0, glints=0, tint_color="white", murk=0, waves=0.55)
    base = plain.numpy()[..., 0].mean()
    v = lit.numpy()[..., 0]
    p10, p50, p99 = np.percentile(v, [10, 50, 99])
    assert abs(v.mean() - base) < 0.06, f"mean not conserved: {v.mean():.3f} vs {base:.3f}"
    assert p99 > base + 0.14, f"caustic lines too weak: p99={p99:.3f}, base={base:.3f}"
    assert p10 < base - 0.04, f"dim cells too flat: p10={p10:.3f}, base={base:.3f}"
    assert p99 - p50 > 0.14, f"caustic contrast too low: p99={p99:.3f}, p50={p50:.3f}"
    bright_share = (v > base + 0.14).mean()
    assert 0.01 < bright_share < 0.28, f"caustics should be thin lines, bright_share={bright_share:.3f}"


def test_clear_glass_shape_reads_over_dark_background():
    """Thick clear glass letters read over dark pictures via bright rim highlights and refraction."""
    n = 160
    a = np.full((n, n, 4), 0.08, np.float32)
    a[..., 3] = 1.0
    layer = dd.Layer.from_numpy(a)
    shape = dd.text_field("G", x=80, y=120, font_size=130, align="center", like=layer)
    layer.glass_shape(shape, caustics=0)
    rgb = layer.numpy()[..., :3]
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    inside = shape.numpy() > 0.2
    assert lum[inside].max() > 0.35, f"rim highlight too dim on dark ground: {lum[inside].max():.3f}"
    assert np.percentile(lum[inside], 95) > 0.18, "clear glass rim should stand out over dark ground"


def test_drop_rim_highlights_are_smooth_without_single_pixel_speckle():
    """Close-up water drop rims antialias smoothly without single-pixel bright speckle."""
    n = 160
    a = np.full((n, n, 4), 0.25, np.float32)
    a[..., 3] = 1.0
    layer = dd.Layer.from_numpy(a)
    # Single large spherical-cap drop pinned as a deterministic analytical height field.
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    r = 46.0
    rho = np.hypot(xx - 80.0, yy - 80.0) / r
    cap = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(rho, 1.0) ** 2))
    foot = np.clip((1.0 - rho) / (1.25 / r), 0.0, 1.0)
    foot = foot * foot * (3.0 - 2.0 * foot)
    h = dd.Field((cap * foot * r * 0.45).astype(np.float32), extent=layer.extent)
    layer.glass(height=h, ior=1.33, reflection=1.4, environment="window")
    lum = layer.numpy()[..., :3].mean(axis=-1)
    # Measure isolated 1-pixel spikes against the 4-neighbor average around the rim band.
    nb = 0.25 * (lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:])
    spike = np.abs(lum[1:-1, 1:-1] - nb)
    rim_band = (rho[1:-1, 1:-1] > 0.85) & (rho[1:-1, 1:-1] < 1.08)
    assert np.percentile(spike[rim_band], 99) < 0.09, f"rim speckle detected: {np.percentile(spike[rim_band], 99):.3f}"


def test_wet_glass_fog_and_trails_behave_physically():
    """Fog mists the glass between drops and running trails wipe clearer streaks through the mist."""
    n = 128
    a = np.ones((n, n, 4), np.float32)
    a[..., :3] = (((np.arange(n) // 3) % 2) * 0.8 + 0.1)[None, :, None]
    layer = dd.Layer.from_numpy(a)
    dry = layer.copy().wet_glass(drop_radius=6, drops=0.0, fog=0.0, trails=0.0, blur=0.0, reflection=0)
    foggy = layer.copy().wet_glass(drop_radius=6, drops=0.0, fog=1.0, trails=0.0, blur=0.0, reflection=0)
    trailed = layer.copy().wet_glass(drop_radius=6, drops=0.4, fog=1.0, trails=1.0, blur=0.0, reflection=0)
    assert foggy.numpy()[..., 0].std() < 0.6 * dry.numpy()[..., 0].std()
    assert trailed.numpy()[..., 0].std() > foggy.numpy()[..., 0].std() + 0.02



def _picture(px):
    """The same 400-unit picture at any pixel size."""
    lay = dd.Layer(400.0, 400.0, density=px / 400.0, background="#e9e2d0")
    lay.text("Ab", 200, 250, font_size=230, align="center", font="Inter", weight=900, fill="#c23b2a")
    return lay


@pytest.mark.parametrize(
    "op,kw",
    [
        ("glass", {"surface": "reeded"}),
        ("glass", {"surface": "frosted"}),
        ("glass", {"surface": "hammered"}),
        ("wet_glass", {}),
        ("water", {"points": [(150, 150)]}),
        ("magnifier", {"radius": 120}),
    ],
)
def test_preview_matches_the_final(op, kw):
    """A small preview looks like the large final, only less sharp."""
    small = getattr(_picture(100), op)(**kw).numpy()
    big = getattr(_picture(400), op)(**kw).numpy()
    down = big.reshape(100, 4, 100, 4, 4).mean(axis=(1, 3))
    diff = np.abs(small - down)[..., :3].mean()
    # Caustic lines and sun glints finer than a preview pixel cannot match exactly.
    tol = 0.07 if op == "water" else 0.045
    assert diff < tol, f"{op}: preview differs from the final by {diff:.3f}"
