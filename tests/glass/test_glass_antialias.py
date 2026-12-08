"""Antialiasing tests for glass refraction over slightly-angled high-contrast stripes."""

import numpy as np
import pytest

import doodla as dd


def _tilted_stripes(doc: float = 256.0, density: float = 1.0, freq: float = 14.0, tilt: float = 0.35) -> dd.Layer:
    """Analytically antialiased high-contrast vertical stripes tilted slightly."""
    px = int(round(doc * density))
    y, x = (np.mgrid[0:px, 0:px].astype(np.float32) + 0.5) / px
    phase = (x * freq + tilt * y) % 1.0
    fw = np.hypot(freq, tilt) / px
    d_white = np.minimum(phase, 0.5 - phase)
    d_dark = np.minimum(phase - 0.5, 1.0 - phase)
    sd = np.where(phase < 0.5, d_white, -d_dark)
    s = np.clip(sd / fw + 0.5, 0.0, 1.0)
    rgba = np.ones((px, px, 4), np.float32)
    rgba[..., :3] = (s * 0.9 + 0.05)[..., None]
    return dd.Layer.from_numpy(rgba, density=density)


def _downsample2x(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    return arr.reshape(h // 2, 2, w // 2, 2, *arr.shape[2:]).mean(axis=(1, 3))


def _luma(layer: dd.Layer) -> np.ndarray:
    rgb = layer.numpy()[..., :3]
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def test_glass_shape_on_tilted_stripes_is_smooth_and_crisp():
    """Refracting slightly-angled high-contrast stripes through curved glass type avoids jaggies."""
    l1 = _tilted_stripes(256.0, density=1.0)
    l2 = _tilted_stripes(256.0, density=2.0)
    s1 = dd.text_field("O", x=128, y=128, font_size=200, align="center", valign="center", like=l1)
    s2 = dd.text_field("O", x=128, y=128, font_size=200, align="center", valign="center", like=l2)
    l1.glass_shape(s1, reflection=0, caustics=0, dispersion=0)
    l2.glass_shape(s2, reflection=0, caustics=0, dispersion=0)

    a1 = l1.numpy()[..., :3]
    a2 = _downsample2x(l2.numpy()[..., :3])
    inside = s1.numpy() > 0.2
    diff = np.abs(a1 - a2)
    rmse = float(np.sqrt(np.mean(diff**2)))
    assert rmse < 0.055, f"glass_shape aliasing vs 2x reference too high: rmse={rmse:.4f}"
    assert float(diff[inside].mean()) < 0.06, f"mean error inside curved bevel too high: {diff[inside].mean():.4f}"

    lum = _luma(l1)
    # Refracted stripes inside the bevel should contain smooth antialiased gray transitions,
    # while un-refracted stripes outside keep full black-to-white contrast.
    midtones = ((lum > 0.15) & (lum < 0.85) & inside).mean() / inside.mean()
    assert midtones > 0.20, f"expected smooth antialiased transitions inside glass_shape, got {midtones:.3f}"
    outside = s1.numpy() == 0.0
    assert float(np.percentile(lum[outside], 95) - np.percentile(lum[outside], 5)) > 0.85


@pytest.mark.parametrize(
    "name,fn,max_rmse",
    [
        ("reeded_45", lambda lay: lay.glass(surface="reeded", angle="45deg", scale=8, reflection=0, dispersion=0), 0.10),
        ("reeded_vert", lambda lay: lay.glass(surface="reeded", scale=12, reflection=0, dispersion=0), 0.13),
        ("blocks", lambda lay: lay.glass(surface="blocks", scale=64, reflection=0, dispersion=0), 0.09),
        ("seeded", lambda lay: lay.glass(surface="seeded", scale=32, reflection=0, dispersion=0), 0.08),
        (
            "water_ring",
            lambda lay: lay.water(
                waves=0.1, points=[(128, 128)], ripple=8.0, t=0.6, reflection=0, caustics=0, glints=0, dispersion=0
            ),
            0.09,
        ),
        ("magnifier_05", lambda lay: lay.magnifier(power=0.5, radius=90, rim=2.0, reflection=0, dispersion=0), 0.055),
    ],
)
def test_refracted_tilted_stripes_match_supersampled_reference(name, fn, max_rmse):
    """High-contrast slightly-angled stripes refracted through steep optics closely match 2x SSAA."""
    l1 = _tilted_stripes(256.0, density=1.0)
    l2 = _tilted_stripes(256.0, density=2.0)
    fn(l1)
    fn(l2)
    diff = np.abs(l1.numpy()[..., :3] - _downsample2x(l2.numpy()[..., :3]))
    rmse = float(np.sqrt(np.mean(diff**2)))
    assert rmse < max_rmse, f"{name}: 1x vs 2x SSAA rmse={rmse:.4f} exceeds {max_rmse}"


def test_reducing_lens_and_rim_avoid_stair_stepping():
    """A 0.5x reducing lens antialiases minified tilted stripes and its thin metallic rim smoothly."""
    l1 = _tilted_stripes(256.0, density=1.0)
    l1.magnifier(power=0.5, radius=90, rim=2.0, rim_color="#c5a258", reflection=0, dispersion=0)
    lum = _luma(l1)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32) + 0.5
    r = np.hypot(xx - 128.0, yy - 128.0)

    # Vertical second difference along minified near-vertical stripes stays tiny (no stair-step jaggies).
    d2y = np.abs(lum[:-2, 1:-1] - 2.0 * lum[1:-1, 1:-1] + lum[2:, 1:-1])
    interior = r[1:-1, 1:-1] < 84.0
    assert float(np.percentile(d2y[interior], 99)) < 0.06, (
        f"minified stripes stair-stepped inside lens: d2y p99={np.percentile(d2y[interior], 99):.4f}"
    )

    # Rim shading closely matches a 2x-supersampled reference on a flat dark background.
    bg1 = np.full((256, 256, 4), 0.15, np.float32)
    bg1[..., 3] = 1.0
    bg2 = np.full((512, 512, 4), 0.15, np.float32)
    bg2[..., 3] = 1.0
    r1 = dd.Layer.from_numpy(bg1, density=1.0)
    r2 = dd.Layer.from_numpy(bg2, density=2.0)
    r1.magnifier(power=0.5, radius=90, rim=2.0, rim_color="#c5a258", reflection=0, dispersion=0)
    r2.magnifier(power=0.5, radius=90, rim=2.0, rim_color="#c5a258", reflection=0, dispersion=0)
    rim_band = (r >= 88.5) & (r <= 93.5)
    rim_diff = np.abs(_luma(r1)[rim_band] - _downsample2x(_luma(r2))[rim_band])
    rim_rmse = float(np.sqrt(np.mean(rim_diff**2)))
    assert rim_rmse < 0.03, f"magnifier rim aliasing too high: rmse={rim_rmse:.4f}"


def test_heat_haze_on_tilted_stripes_has_smooth_c1_shimmer():
    """Heat haze refracts tilted stripes smoothly without coarse-grid bilinear stair-stepping."""
    lay = _tilted_stripes(256.0, density=1.0)
    lay.heat_haze(strength=6.0, scale=24.0, falloff=0.0)
    lum = _luma(lay)
    d2y = np.abs(lum[:-2, 1:-1] - 2.0 * lum[1:-1, 1:-1] + lum[2:, 1:-1])
    assert float(d2y.mean()) < 0.025, f"heat_haze vertical roughness too high: mean d2y={d2y.mean():.4f}"
    assert float(np.percentile(d2y, 99)) < 0.25, f"heat_haze vertical stair-step too high: p99={np.percentile(d2y, 99):.4f}"
    # Contrast stays crisp without washing out the stripes.
    assert float(np.percentile(lum, 95) - np.percentile(lum, 5)) > 0.85
