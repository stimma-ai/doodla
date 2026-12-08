"""Growth progress `t`: a part-grown result is a prefix of the fully grown one, so a
sequence of `t` values grows smoothly, with no branch jumping or reshuffling."""

import numpy as np
import pytest

import doodla as dd

SIZE = (300, 300)
TS = [round(0.1 * k, 1) for k in range(1, 11)]

GENERATORS = {
    "vine": {"seed": 3},
    "tree": {"seed": 2},
    "lightning": {"seed": 0, "jagged": 1, "branches": 2},
    "frost": {"seed": 1},
    "wreath": {"seed": 1},
    "garland": {"seed": 1},
    "roots": {"seed": 1},
    "veins": {"seed": 1},
    "rivers": {"seed": 1},
    "cracks": {"seed": 1},
    "aggregate": {"seed": 2, "particles": 600},
    "lsystem": {"seed": 1},
    "colonize": {"start": (150, 290), "spacing": 15, "seed": 1},
}


def _on_segment(p, a, b, tol):
    ab = b - a
    u = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(a + u * ab - p) <= tol


def assert_prefix(part, whole):
    """Every line of `part` is the start of the line at the same index of `whole`,
    with the growing tip somewhere on the next segment."""
    assert len(part) <= len(whole)
    for i, (a, b) in enumerate(zip(part, whole)):
        a, b = np.asarray(a), np.asarray(b)
        n = len(a)
        assert 2 <= n <= len(b), (i, n, len(b))
        np.testing.assert_array_equal(a[:-1], b[:n - 1], err_msg=f"line {i}")
        if not np.array_equal(a[-1], b[n - 1]):
            scale = max(1.0, float(np.abs(b[:, :2]).max()))
            assert _on_segment(a[-1, :2], b[n - 2, :2], b[n - 1, :2], 1e-5 * scale), f"line {i} tip"
            assert a[-1, 2] <= max(b[n - 2, 2], b[n - 1, 2]) + 1e-5


@pytest.mark.parametrize("name", list(GENERATORS))
def test_part_grown_is_a_prefix_of_fully_grown(name):
    frames = [getattr(dd, name)(extent=SIZE, progress=t, **GENERATORS[name]) for t in TS]
    assert frames[-1] and sum(len(l) for l in frames[0]) < sum(len(l) for l in frames[-1])
    for before, after in zip(frames, frames[1:]):
        assert_prefix(before, after)
    for f in frames:
        assert_prefix(f, frames[-1])


@pytest.mark.parametrize("name", list(GENERATORS))
def test_nothing_at_t_zero(name):
    assert getattr(dd, name)(extent=SIZE, progress=0, **GENERATORS[name]) == []


def _ink(lines):
    layer = dd.Layer(*SIZE, density=1.0)
    layer.draw_branches(lines, color="black")
    return layer.numpy()[..., 3]


@pytest.mark.parametrize("name", ["vine", "tree", "lightning", "frost"])
def test_drawn_frames_only_add_ink(name):
    prev = None
    for t in TS:
        ink = _ink(getattr(dd, name)(extent=SIZE, progress=t, **GENERATORS[name]))
        if prev is not None:
            # Whatever was drawn stays drawn (allowing for the antialiased growing tips).
            lost = (prev > 0.6) & (ink < 0.4)
            assert lost.sum() <= 3, (t, int(lost.sum()))
            assert ink.sum() >= prev.sum() - 1e-3
        prev = ink


def test_reaction_diffusion_grows_outward_keeping_its_structure():
    frames = [dd.reaction_diffusion(extent=(160, 160), pattern="coral", scale=10, grow_from=[(80, 80)], progress=t, seed=3)
              .numpy() for t in TS]
    for before, after in zip(frames, frames[1:]):
        on = before > 0.5
        # The growing front reshapes a little; what grew stays.
        assert after[on].mean() > 0.75, after[on].mean()
        assert (after > 0.5).sum() >= on.sum()


def test_lightning_forks_never_float_free():
    for t in (0.05, 0.2, 0.5):
        lines = dd.lightning(extent=(400, 400), seed=0, jagged=1, branches=2, progress=t)
        # Every fork starts on a point of a line listed (and shown) before it.
        seen = {tuple(p) for p in np.asarray(lines[0])[:, :2]}
        for l in lines[1:]:
            a = np.asarray(l)
            assert tuple(a[0, :2]) in seen
            seen.update(tuple(p) for p in a[:, :2])
