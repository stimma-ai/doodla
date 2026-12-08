"""Marbling: the bath API, named patterns, rendering, paper transfer and errors."""

import numpy as np
import pytest

import doodla as dd
from conftest import assert_deterministic, assert_golden

PATTERNS = [c for s in dd.ops() if s["name"] == "marble" for p in s["params"] if p["name"] == "pattern"
            for c in p["choices"]]
INCH = 100.0


def layer(size=200.0, px=96):
    return dd.Layer(size, size, density=px / size)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_every_pattern_inks_the_layer(pattern):
    lay = layer().marble(pattern=pattern, _inch=INCH, _seed=3)
    a = lay.numpy()
    assert np.isfinite(a).all()
    cover = a[..., 3].mean()
    assert cover > 0.85, cover


def test_suminagashi_paper_default_and_transparent_option():
    # Default bare suminagashi lays onto warm paper (fully opaque).
    bare = layer().marble(pattern="suminagashi", _inch=INCH, _seed=3).numpy()
    assert bare[..., 3].min() > 0.99

    # Explicit transparency options leave un-inked water clear.
    trans = layer().marble(pattern="suminagashi", transparent=True, _inch=INCH, _seed=3).numpy()
    assert trans[..., 3].min() < 0.01 and trans[..., 3].mean() < 0.85
    clear_paper = layer().marble(pattern="suminagashi", paper_color="clear", _inch=INCH, _seed=3).numpy()
    assert np.array_equal(trans, clear_paper)

    # Custom paper color shows through un-inked areas.
    tinted = layer().marble(pattern="suminagashi", paper_color="#cce0f0", _inch=INCH, _seed=3).numpy()
    uninked = trans[..., 3] < 1e-4
    assert uninked.sum() > 200
    assert np.allclose(tinted[uninked, :3], [0xcc / 255.0, 0xe0 / 255.0, 0xf0 / 255.0], atol=0.01)

    # Already-opaque layer beneath is preserved untouched where water is un-inked.
    bg = np.zeros((96, 96, 4), dtype=np.float32)
    bg[..., :] = [0.2, 0.35, 0.5, 1.0]
    lay = dd.Layer.from_numpy(bg, density=96 / 200.0).marble(pattern="suminagashi", _inch=INCH, _seed=3).numpy()
    assert np.allclose(lay[uninked, :3], [0.2, 0.35, 0.5], atol=1e-4)


def test_bath_methods_chain_and_report_facts():
    b = dd.marble_bath(colors=["navy", ("gold", 2), "ivory"], extent=(200, 200), _inch=INCH, _seed=1)
    assert isinstance(b, dd.Bath)
    out = (b.sprinkle(radius=12, coverage=1.5)
           .comb(angle="90deg", spacing=30)
           .bouquet_comb(angle="90deg", spacing=40)
           .tine(center=(100, 100), angle=0.3, shift=40)
           .stir(center=(100, 100), radius=50)
           .vortex(center=(60, 60), radius=25, turns=0.8)
           .stylus([(10, 10), (100, 150), (190, 20)], width=6)
           .spiral(center=(150, 150), radius=40)
           .blow(strength=0.5)
           .rings(center=(50, 150), count=10, colors=["black", "clear"])
           .drop(center=(100, 100), radius=20, color="crimson", veins=0.8)
           .rock()
           .pattern("feather"))
    assert out is not None
    info = b.info()
    assert info["drops"] > 50 and info["steps"] >= info["drops"] // 10
    assert info["size"] == [200.0, 200.0]
    lay = layer().marble(b)
    assert lay.numpy()[..., 3].mean() > 0.9


def test_drop_pushes_ink_outward_and_keeps_its_area():
    b = dd.marble_bath(colors=["black"], extent=(100, 100))
    b.drop(center=(50, 50), radius=20, color="black")
    b.drop(center=(50, 50), radius=20, color="white")
    lay = dd.Layer(100, 100, density=2.0).marble(b, variation=0, opacity=1)
    a = lay.numpy()
    white = (a[..., 0] > 0.5) & (a[..., 3] > 0.5)
    black = (a[..., 0] < 0.5) & (a[..., 3] > 0.5)
    disc = np.pi * 20 * 20 * 4  # pixels at density 2
    assert abs(white.sum() / disc - 1) < 0.03
    assert abs(black.sum() / disc - 1) < 0.03
    # The black drop became a ring around the white one.
    assert white[100, 100] and black[100, 100 + 2 * 24]


def test_weights_set_each_colors_share():
    lay = dd.Layer(400, 400, density=0.5)
    lay.marble(pattern="stone", colors=[("#000000", 1), ("#ff0000", 1), ("#0000ff", 3)], _inch=INCH, variation=0)
    a = lay.numpy()
    red = ((a[..., 0] > 0.5) & (a[..., 2] < 0.5)).mean()
    blue = ((a[..., 2] > 0.5) & (a[..., 0] < 0.5)).mean()
    assert blue > 1.8 * red


def test_paper_tooth_lightens_ink_in_the_valleys():
    def on_white(**kw):
        white = dd.Layer.from_numpy(np.ones((100, 100, 4), np.float32), density=0.5)
        return white.marble(pattern="stone", _inch=INCH, **kw).numpy()

    smooth, rough = on_white(tooth=1.0), on_white(tooth=0.2)
    assert rough[..., :3].mean() > smooth[..., :3].mean() + 0.03
    assert rough[..., 3].min() > 0.999
    lay = dd.Layer(200, 200, density=0.5)
    lay.paper("rough", _inch=INCH)
    f = dd.paper_sheet("rough", _inch=INCH, like=lay)
    lay.marble(pattern="nonpareil", tooth=f["tooth"], absorbency=f["absorbency"], _inch=INCH)
    assert lay.numpy()[..., 3].min() > 0.9


def test_ink_on_an_empty_layer_is_opaque():
    # Opacity and tooth let paper show through; with no paper beneath, the ink is the
    # sheet. A translucent film would let a viewer's checkerboard or page show through.
    for kw in ({}, {"opacity": 0.5}, {"tooth": 0.1}):
        a = dd.Layer(200, 200, density=0.5).marble(pattern="stone", _inch=INCH, **kw).numpy()
        assert a[..., 3].min() > 0.999, kw


def test_same_program_same_pixels_and_scale_independent():
    a = dd.Layer(300, 300, density=0.4).marble(pattern="getgel", _inch=INCH, _seed=5).numpy()
    b = dd.Layer(300, 300, density=0.4).marble(pattern="getgel", _inch=INCH, _seed=5).numpy()
    assert np.array_equal(a, b)
    c = dd.Layer(300, 300, density=0.4).marble(pattern="getgel", _inch=INCH, _seed=6).numpy()
    assert np.abs(a - c).mean() > 0.02
    # A 4x denser render, box-filtered down, matches the preview.
    hi = dd.Layer(300, 300, density=1.6).marble(pattern="getgel", _inch=INCH, _seed=5).numpy()
    down = hi.reshape(120, 4, 120, 4, 4).mean(axis=(1, 3))
    assert np.abs(down - a).mean() < 0.04


def test_errors_are_helpful():
    with pytest.raises(ValueError, match="Did you mean 'chevron'"):
        layer().marble(pattern="chevorn")
    with pytest.raises(ValueError, match="extent=\(width, height\)"):
        dd.marble_bath().sprinkle()
    with pytest.raises(ValueError, match="weights has 1 numbers but colors has 2"):
        dd.marble_bath(colors=["red", "blue"], weights=[1])
    with pytest.raises(TypeError, match="Did you mean 'spacing'"):
        dd.marble_bath(extent=(10, 10)).comb(spacng=3)


def test_camel_case_names():
    b = dd.marbleBath(extent=(100, 100), _inch=INCH)
    b.pattern("stone")
    dd.Layer(100, 100).marble(b, variation=0.1)


def test_deterministic_across_threads():
    assert_deterministic(
        """
        import doodla as dd
        img = dd.Layer(300, 300, density=0.48)
        img.marble(pattern="french_curl", _inch=100.0, _seed=2, veins=0.5)
        """
    )
    assert_deterministic(
        """
        import doodla as dd
        img = dd.Layer(300, 300, density=0.48)
        img.marble(pattern="peacock", _inch=100.0, _seed=4)
        """
    )


def test_golden_nonpareil():
    lay = dd.Layer(200, 200, density=0.64).marble(pattern="nonpareil", _inch=INCH, _seed=4)
    assert_golden(lay, "marble-nonpareil")


def test_bath_repr_and_preview():
    b = dd.marble_bath(extent=(300, 200), _inch=INCH).pattern("chevron")
    assert repr(b).startswith("<doodla Bath:") and "300 x 200" in repr(b)
    lay = b.preview(width_px=150, veins=0.3)
    assert lay.size == (150, 100) and lay.numpy()[..., 3].mean() > 0.9
    with pytest.raises(ValueError, match="no size"):
        dd.marble_bath().preview()
