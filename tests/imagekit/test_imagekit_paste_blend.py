"""``paste()`` combines with the standard blend modes and an opacity."""

from __future__ import annotations

import numpy as np

import doodla as dd


def test_paste_multiply_darkens_by_the_picture():
    base = dd.Layer(40, 40, background=(200, 100, 50))
    grime = dd.Layer(40, 40, background=(128, 128, 128))
    base.paste(grime, center=(20, 20), blend="multiply")
    px = base.numpy()[20, 20, :3] * 255
    assert np.allclose(px, [200 * 128 / 255, 100 * 128 / 255, 50 * 128 / 255], atol=2)


def test_paste_opacity_mixes():
    base = dd.Layer(40, 40, background=(0, 0, 0))
    white = dd.Layer(40, 40, background=(255, 255, 255))
    base.paste(white, center=(20, 20), opacity=0.5)
    assert 0.45 < base.numpy()[20, 20, 0] < 0.8


def test_paste_normal_is_unchanged():
    a = dd.Layer(40, 40, background=(10, 20, 30))
    b = dd.Layer.copy(a)
    pic = dd.Layer(10, 10, background=(250, 0, 0))
    a.paste(pic, center=(15, 15))
    b.paste(pic, center=(15, 15), blend="normal", opacity=1.0)
    assert np.array_equal(a.numpy(), b.numpy())
