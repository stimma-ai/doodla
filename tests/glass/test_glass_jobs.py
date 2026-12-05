"""The common jobs are one call each, with defaults that look right."""

import numpy as np

import doodla as dd


def picture(n=160):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    a = np.ones((n, n, 4), np.float32)
    a[..., 0] = 0.5 + 0.5 * np.sin(9 * xx)
    a[..., 1] = yy
    a[..., 2] = ((xx * 10).astype(int) % 2) * 0.7 + 0.15
    return dd.Layer.from_numpy(a)


def changed(before, after, where=np.s_[:, :]):
    return np.abs(after.numpy() - before.numpy())[where].mean()


def test_behind_frosted_glass():
    lay = picture()
    out = lay.copy().glass(surface="frosted")
    assert out.numpy()[..., 0].std() < 0.8 * lay.numpy()[..., 0].std()


def test_reeded_glass_over_a_picture_and_a_reeded_panel():
    lay = picture()
    assert changed(lay, lay.copy().glass()) > 0.02
    panel = lay.copy().glass_panel(x=20, y=20, w=120, h=120, surface="reeded")
    assert changed(lay, panel, np.s_[50:110, 50:110]) > 0.02


def test_rain_on_a_window():
    lay = picture()
    assert changed(lay, lay.copy().wet_glass()) > 0.02


def test_a_glass_panel_with_text_on_it():
    lay = picture()
    plain = lay.copy().glass_panel(x=20, y=40, w=120, h=80)
    text = lay.copy().glass_panel(x=20, y=40, w=120, h=80, text="Hi", text_color="white")
    d = np.abs(text.numpy() - plain.numpy())[..., :3].max(-1)
    ys, xs = np.nonzero(d > 0.1)
    assert len(ys) > 50
    # The text sits inside the panel.
    assert ys.min() >= 40 and ys.max() < 120 and xs.min() >= 20 and xs.max() < 140


def test_these_letters_as_glass():
    lay = picture()
    out = lay.copy().glass_shape("Glass")
    d = np.abs(out.numpy() - lay.numpy())[..., :3].max(-1)
    ys, xs = np.nonzero(d > 0.05)
    assert len(ys) > 500
    assert 30 < xs.mean() < 130 and 30 < ys.mean() < 130
