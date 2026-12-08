"""How far the picture lies behind reeded glass: close keeps type readable, far
scrambles it into mirrored slivers."""

import numpy as np

import doodla as dd

PITCH = 24.0


def _card():
    lay = dd.Layer(256.0, 256.0, density=1.0, background="#f4efe4")
    lay.text("OPEN", 128, 128, font_size=90, weight=900, align="center", valign="center", fill="#1f3a6b")
    return lay


def _likeness(**kw):
    """Correlation between the type and the type seen through reeds."""
    def luma(a):
        return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]

    src = luma(_card().numpy())
    lay = _card()
    lay.glass(surface="reeded", scale=PITCH, irregularity=0, **kw)
    return float(np.corrcoef(src.ravel(), luma(lay.numpy()).ravel())[0, 1])


def test_type_right_behind_reeded_glass_stays_readable():
    assert _likeness() > 0.78


def test_a_larger_gap_scrambles_the_type():
    near, far = _likeness(thickness=PITCH), _likeness(thickness=4.4 * PITCH)
    assert far < 0.72 and far < near - 0.1, (near, far)
