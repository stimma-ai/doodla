"""Leaves keep one size while a structure grows: the default leaf size comes from
the fully grown structure, not from the tips grown so far."""

import numpy as np
import pytest

import doodla as dd

TS = [round(0.1 * k, 1) for k in range(1, 11)]
GENERATORS = {
    "tree": {"seed": 2},
    "vine": {"seed": 3},
    "wreath": {"seed": 1},
    "colonize": {"start": (150, 290), "spacing": 15, "seed": 1},
}


def _probe_leaf(lines):
    """Draws the frame with a fixed extra line beside it (first, so its random rolls
    never change) and returns the leaf ink of that line alone."""
    probe = np.array([[420.0, 150.0, 3.0], [460.0, 150.0, 2.0]], np.float32)
    lines.insert(0, probe)
    layer = dd.Layer(600.0, 300.0, density=1.0)
    layer.draw_branches(lines, color="#00000000", leaves=1.0, leaf_color="black", variety=0.0, seed=4)
    return layer.numpy()[:, 320:, 3]


@pytest.mark.parametrize("name", list(GENERATORS))
def test_leaf_size_is_the_same_at_every_t(name):
    frames = [getattr(dd, name)(extent=(300, 300), progress=t, **GENERATORS[name]) for t in TS]
    assert all(f.tip_width == frames[-1].tip_width for f in frames)
    inks = [_probe_leaf(f) for f in frames]
    assert inks[-1].sum() > 50
    for t, ink in zip(TS, inks):
        np.testing.assert_allclose(ink, inks[-1], atol=1e-4, err_msg=f"t={t}")


def test_explicit_tip_width_wins():
    lines = dd.tree(extent=(300, 300), seed=2, progress=0.3)
    a = dd.Layer(300.0, 300.0, density=1.0).draw_branches(lines, leaves=1, tip_width=0.5).numpy()
    b = dd.Layer(300.0, 300.0, density=1.0).draw_branches(lines, leaves=1, tip_width=2.0).numpy()
    assert b[..., 3].sum() > a[..., 3].sum() * 1.5
