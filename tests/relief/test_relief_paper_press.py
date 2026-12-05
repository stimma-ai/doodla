"""Regression tests for authentic blind-embossed and letterpress-debossed paper physics."""

import numpy as np

import doodla as dd


def _disc(n=160, r=0.26, density=1.0):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    d = np.hypot(xx - n / 2, yy - n / 2)
    cov = np.clip(n * r - d + 0.5, 0.0, 1.0)
    return dd.Field(cov, extent=(0, 0, n / density, n / density))


def _flat_paper(n=160, color=(0.95, 0.93, 0.88), density=1.0):
    a = np.ones((n, n, 4), np.float32)
    a[..., :3] = color
    return dd.Layer.from_numpy(a, density=density)


def _textured_paper(n=160, base=(0.94, 0.91, 0.85), amp=0.045, density=1.0):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    tooth = (
        np.sin(xx * 0.95) * np.cos(yy * 0.85) * 0.55
        + np.sin((xx + yy) * 1.45) * 0.45
    )
    a = np.ones((n, n, 4), np.float32)
    for c in range(3):
        a[..., c] = np.clip(base[c] + amp * tooth, 0.0, 1.0)
    return dd.Layer.from_numpy(a, density=density)


def test_blind_press_matte_dark_cardstock_has_no_plastic_specular():
    """Default emboss and deboss on black cardstock stay velvety matte with zero plastic gloss."""
    n = 160
    bg = (0.114, 0.114, 0.125)  # #1d1d20
    shape = _disc(n, r=0.25, density=10.0)

    for op in ("emboss", "deboss"):
        lay = _flat_paper(n, color=bg, density=10.0)
        getattr(lay, op)(shape)
        rgb = lay.numpy()[..., :3]
        lum = rgb.mean(-1)

        # Far corner untouched.
        assert np.allclose(rgb[3, 3], bg, atol=2e-3), op
        # Strictly matte: no bright plastic specular spike (the old sheen=0.06 spiked above 0.34).
        assert lum.max() < 0.24, (op, float(lum.max()))
        # Still clearly legible via velvety diffuse grazing lift and dark crease shadow.
        bg_lum = sum(bg) / 3.0
        assert lum.max() - bg_lum > 0.02, (op, float(lum.max() - bg_lum))
        assert bg_lum - lum.min() > 0.015, (op, float(bg_lum - lum.min()))

    # Explicit satin sheen > 0 raises the lit shoulder above default matte sheen=0.
    matte = _flat_paper(n, color=bg, density=10.0).emboss(shape).numpy()[..., :3].max()
    satin = _flat_paper(n, color=bg, density=10.0).emboss(shape, sheen=0.25).numpy()[..., :3].max()
    assert satin > matte + 0.01, (matte, satin)


def test_blind_press_cream_rag_shadows_stay_luminous():
    """Blind press shadows on cream cotton rag stay soft and luminous, never crushed black."""
    n = 160
    density = 12.0  # close-up density (~300 dpi)
    bg = (0.95, 0.93, 0.88)
    # Mix a broad shape and a thin stroke to verify neither crushes shadows.
    cov = np.zeros((n, n), np.float32)
    cov[32:128, 24:76] = 1.0
    cov[32:128, 114:118] = 1.0
    shape = dd.Field(cov, extent=(0, 0, n / density, n / density))

    for op in ("emboss", "deboss"):
        lay = _flat_paper(n, color=bg, density=density)
        getattr(lay, op)(shape)
        lum = lay.numpy()[..., :3].mean(-1)
        assert lum.min() > 0.58, (op, float(lum.min()))
        assert lum.max() - lum.min() > 0.08, (op, float(lum.max() - lum.min()))


def test_deboss_produces_subtle_counter_bulge_outside_rim():
    """Debossing displaces paper fibers into a gentle raised counter-bulge just outside the rim."""
    n = 180
    density = 10.0
    bg = (0.86, 0.84, 0.79)
    r_px = 42.0
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    d = np.hypot(xx - n / 2, yy - n / 2)
    shape = dd.Field(np.clip(r_px - d + 0.5, 0.0, 1.0), extent=(0, 0, n / density, n / density))

    lay = _flat_paper(n, color=bg, density=density)
    lay.deboss(shape, depth=0.40, width=0.80, light_angle="-135deg")
    rgb = lay.numpy()[..., :3]
    lum = rgb.mean(-1)
    bg_lum = sum(bg) / 3.0

    # Far flat sheet remains exact.
    assert np.allclose(rgb[3, 3], bg, atol=2e-3)

    # Inside the impression wall: UL faces away from the upper-left light (dark) and LR faces it (bright).
    # Outside the rim in the displaced-fiber counter-bulge band (~10..16 px outside edge), the polarity
    # reverses subtly: the outer ramp of the raised bulge catches light on UL and shades gently on LR.
    c = n // 2
    inner_ul = [lum[c - k, c - k] for k in range(int((r_px - 6) / 1.414), int((r_px - 1) / 1.414))]
    inner_lr = [lum[c + k, c + k] for k in range(int((r_px - 6) / 1.414), int((r_px - 1) / 1.414))]
    outer_ul = [lum[c - k, c - k] for k in range(int((r_px + 9) / 1.414), int((r_px + 17) / 1.414))]
    outer_lr = [lum[c + k, c + k] for k in range(int((r_px + 9) / 1.414), int((r_px + 17) / 1.414))]
    assert min(inner_ul) < bg_lum - 0.05, (min(inner_ul), bg_lum)
    assert max(inner_lr) > bg_lum + 0.03, (max(inner_lr), bg_lum)
    assert max(outer_ul) > bg_lum + 0.003, (max(outer_ul), bg_lum)
    assert min(outer_lr) < bg_lum - 0.003, (min(outer_lr), bg_lum)


def test_blind_press_preserves_paper_grain_continuity():
    """Emboss/deboss keeps underlying paper grain continuous while subtly compressing die tooth."""
    n = 180
    density = 10.0
    shape = _disc(n, r=0.28, density=density)
    base = _textured_paper(n, density=density)
    orig = base.numpy()[..., :3]
    orig_inside_std = float(orig[72:108, 72:108].std())
    orig_outside_std = float(orig[8:28, 8:28].std())

    for op in ("emboss", "deboss"):
        lay = base.copy()
        getattr(lay, op)(shape)
        after = lay.numpy()[..., :3]
        inside_std = float(after[72:108, 72:108].std())
        outside_std = float(after[8:28, 8:28].std())

        # Outside paper grain is completely untouched.
        assert abs(outside_std - orig_outside_std) < 1e-4, (op, outside_std, orig_outside_std)
        # Inside pressed face retains natural grain (not obliterated into a smooth sticker),
        # while subtly compressing high-frequency tooth under the brass die.
        assert inside_std > orig_inside_std * 0.45, (op, inside_std, orig_inside_std)
        assert inside_std < orig_inside_std * 0.96, (op, inside_std, orig_inside_std)


def test_blind_press_warm_key_cool_ambient_keeps_flat_exact():
    """Studio warm-key / cool-bounce split subtly warms lit slopes and cools shadows while keeping flat exact."""
    n = 160
    density = 10.0
    bg = (0.85, 0.85, 0.85)
    shape = _disc(n, r=0.26, density=density)

    lay = _flat_paper(n, color=bg, density=density)
    lay.emboss(shape, depth=0.45, width=0.80, light_angle="-135deg")
    rgb = lay.numpy()[..., :3]

    # Flat background stays neutral gray.
    assert np.allclose(rgb[3, 3], bg, atol=2e-3)

    # Lit upper-left slope is slightly warmer (R - B > 0) than shaded lower-right slope (R - B < 0).
    c = n // 2
    k = int(n * 0.26 / 1.414)
    lit_patch = rgb[c - k - 3 : c - k + 4, c - k - 3 : c - k + 4].mean((0, 1))
    shd_patch = rgb[c + k - 3 : c + k + 4, c + k - 3 : c + k + 4].mean((0, 1))
    assert (lit_patch[0] - lit_patch[2]) > (shd_patch[0] - shd_patch[2]) + 0.004, (lit_patch, shd_patch)
