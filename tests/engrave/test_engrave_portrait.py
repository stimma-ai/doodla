"""Portrait and banknote engraving tests: region consistency, calm background
separation, tone reproduction, inset vignettes, and cross-thread determinism."""

import numpy as np
import pytest
from conftest import assert_deterministic

import doodla as dd


def _portrait_field(w=288.0, h=288.0, n=160):
    """A shaded head-and-shoulders silhouette on a dark flat backdrop."""
    xs = (np.arange(n) + 0.5) / n
    ys = (np.arange(n) + 0.5) / n
    gx, gy = np.meshgrid(xs, ys)
    u, v = (gx - 0.5) / 0.25, (gy - 0.42) / 0.28
    r2 = u * u + v * v
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    lam = np.clip(-0.48 * u - 0.36 * v + 0.80 * z, 0.0, 1.0)
    head = r2 < 1.0
    su, sv = (gx - 0.5) / 0.34, (gy - 0.88) / 0.26
    shoulders = (su * su + sv * sv) < 1.0
    tone = np.full((n, n), 0.88, dtype=np.float32)
    tone = np.where(shoulders, np.clip(0.65 - 0.25 * (0.5 - gx), 0.25, 0.78), tone)
    tone = np.where(head, np.clip(1.0 - (0.12 + 0.86 * lam), 0.02, 0.92), tone)
    return dd.Field(tone.astype(np.float32), extent=(0.0, 0.0, w, h))


@pytest.mark.parametrize(
    "kw",
    [
        dict(style="banknote"),
        dict(lines="across", spacing=3.5),
        dict(lines="form", spacing=3.5),
    ],
)
def test_portrait_region_matches_full_render(kw):
    @dd.program(size=("4in", "4in"))
    def prog(p, seed: int = 3):
        p.background("#f7f3ea")
        p.engrave(_portrait_field(p.width, p.height), **kw)

    full = dd.render(prog, density=1.0, facts=False).layer.numpy()
    x, y, rw, rh = 96, 80, 96, 96
    crop = dd.render(prog, density=1.0, region=(x, y, rw, rh), facts=False).layer.numpy()
    assert np.abs(crop - full[y : y + rh, x : x + rw]).max() < 1e-4


@pytest.mark.parametrize(
    "kw",
    [
        dict(style="banknote", gamma=1.0, contrast=0.0, dots=0.0),
        dict(lines="across", spacing=6),
        dict(lines="form", spacing=6),
    ],
)
def test_separated_modes_reproduce_flat_tone(kw):
    for target in (0.2, 0.5, 0.8):
        f = dd.Field(np.full((64, 64), target, np.float32), extent=(0.0, 0.0, 128.0, 128.0))
        layer = dd.Layer(128, 128, background="white")
        layer.engrave(f, color="black", **kw)
        got = 1.0 - layer.numpy()[16:-16, 16:-16, 0].mean()
        assert abs(got - target) < 0.06, (kw, target, got)


def test_banknote_portrait_has_calm_even_background_and_bright_face():
    @dd.program(size=("4in", "4in"))
    def prog(p, seed: int = 3):
        p.background("white")
        p.engrave(_portrait_field(p.width, p.height), style="banknote", color="black")

    arr = dd.render(prog, width=288, facts=False).layer.numpy()
    dark = 1.0 - arr[..., 0]
    # Top-left and top-right corners sit in the dark flat backdrop and should match evenly.
    tl = dark[8:56, 8:56].mean()
    tr = dark[8:56, -56:-8].mean()
    assert tl > 0.72 and tr > 0.72
    assert abs(tl - tr) < 0.03, (tl, tr)
    # Lit upper-left cheek should be much lighter than the dark backdrop.
    lit_face = dark[92:132, 108:148].mean()
    assert lit_face < 0.35, lit_face
    # Background paths in the top backdrop are straight horizontal rules (angle=0).
    paths = dd.Layer(288, 288, background="white").engrave(
        _portrait_field(288.0, 288.0), style="banknote", layers=1, paths=True
    )
    top_bg = [p for p in paths if len(p) >= 8 and p[:, 1].max() < 28.0]
    assert top_bg, "expected background lines across the top backdrop"
    for line in top_bg:
        dy = line[:, 1].max() - line[:, 1].min()
        assert dy < 1e-3, f"background line should be straight horizontal, got dy={dy}"


def test_inset_vignette_region_matches_full_render():
    """An inset portrait on a wider transparent layer (like a banknote oval) stays
    consistent between full and cropped region renders."""
    @dd.program(size=("6in", "3in"))
    def prog(p, seed: int = 5):
        p.background("#eef0e2")
        w, h = p.width, p.height
        face = p.create_graphics(w, h)
        # Draw a shaded portrait inside the central square of the wider canvas.
        f = _portrait_field(h * 0.9, h * 0.9, n=120).numpy()
        rgba = np.ones(f.shape + (4,), np.float32)
        rgba[..., :3] = (1.0 - f)[..., None]
        face.image(rgba, (w - h * 0.9) * 0.5, h * 0.05, h * 0.9, h * 0.9)
        p.engrave(face, style="banknote", spacing=h / 140)

    full = dd.render(prog, density=1.0, facts=False).layer.numpy()
    x, y, rw, rh = 160, 48, 112, 112
    crop = dd.render(prog, density=1.0, region=(x, y, rw, rh), facts=False).layer.numpy()
    assert np.abs(crop - full[y : y + rh, x : x + rw]).max() < 1e-4


def test_banknote_portrait_is_deterministic_across_thread_counts():
    assert_deterministic(
        """
import numpy as np, doodla as dd
n = 96
xs = (np.arange(n) + 0.5) / n
ys = (np.arange(n) + 0.5) / n
gx, gy = np.meshgrid(xs, ys)
u, v = (gx - 0.5) / 0.25, (gy - 0.45) / 0.28
r2 = u * u + v * v
z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
lam = np.clip(-0.5 * u - 0.4 * v + 0.75 * z, 0.0, 1.0)
tone = np.where(r2 < 1.0, np.clip(1.0 - (0.15 + 0.8 * lam), 0.02, 0.92), 0.9).astype(np.float32)
f = dd.Field(tone, extent=(0.0, 0.0, 144.0, 144.0))
layer = dd.Layer(144, 144, background="white")
layer.engrave(f, style="banknote", spacing=3.0, seed=7)
img = layer
"""
    )
