import numpy as np
import pytest

import doodla as dd


def rd(**kw):
    kw.setdefault("extent", (160, 160))
    kw.setdefault("density", 1.0)
    return dd.reaction_diffusion(**kw).numpy()


@pytest.mark.parametrize("pattern", ["spots", "stripes", "maze", "coral", "cells", "fingerprint", "worms", "holes"])
def test_every_pattern_grows(pattern):
    a = rd(pattern=pattern, scale=12)
    assert a.shape == (160, 160)
    assert a.min() >= 0 and a.max() <= 1
    assert 0.05 < a.mean() < 0.95, a.mean()


def test_holes_are_the_inverse_of_spots():
    assert rd(pattern="holes", scale=12).mean() > 0.5 > rd(pattern="spots", scale=12).mean()


def test_same_pattern_at_any_density():
    lo = rd(pattern="maze", scale=16, density=1.0)
    hi = rd(pattern="maze", scale=16, density=3.0)
    hi_down = hi.reshape(160, 3, 160, 3).mean(axis=(1, 3))
    assert np.abs(lo - hi_down).mean() < 0.06


def test_edges_are_one_pixel_wide():
    a = rd(pattern="spots", scale=20, density=2.0)
    partial = ((a > 0.02) & (a < 0.98)).mean()
    full = (a >= 0.98).mean()
    assert partial < full * 0.6


def test_inside_keeps_the_pattern_in_a_shape():
    mask = dd.field_from_function(lambda x, y: (x < 80).astype(np.float32), extent=(160, 160))
    a = rd(pattern="maze", scale=12, inside=mask)
    assert a[:, :70].mean() > 0.2
    assert a[:, 90:].max() < 0.05


def test_grow_from_and_progress():
    seed = [(80, 80)]
    early = rd(pattern="coral", scale=10, grow_from=seed, progress=0.15)
    late = rd(pattern="coral", scale=10, grow_from=seed, progress=1.0)
    assert 0 < early.mean() < late.mean()
    assert early[:20, :20].max() < 0.05


def test_mix_changes_the_pattern_across_the_canvas():
    ramp = dd.field_from_function(lambda x, y: (x > 80).astype(np.float32), extent=(160, 160))
    a = rd(pattern="spots", pattern2="holes", mix=ramp, scale=12)
    assert a[:, :60].mean() < 0.45 < a[:, 100:].mean()


def test_flow_and_angle_line_up_stripes():
    a = rd(pattern="stripes", scale=12, angle=0.0, anisotropy=1.0, extent=(200, 200))
    gx = np.abs(np.diff(a, axis=1)).mean()
    gy = np.abs(np.diff(a, axis=0)).mean()
    assert gy > 2 * gx


@pytest.mark.parametrize("angle", [np.pi / 6, np.pi / 4, np.pi / 3])
def test_off_axis_stripes_align_and_keep_width(angle):
    a = rd(pattern="stripes", scale=14, angle=angle, anisotropy=0.95, extent=(192, 192), seed=3)
    gy, gx = np.gradient(a)
    # Gradient along the stripe direction should be much smaller than perpendicular to it.
    along = np.abs(gx * np.cos(angle) + gy * np.sin(angle)).mean()
    across = np.abs(-gx * np.sin(angle) + gy * np.cos(angle)).mean()
    assert across > 2.2 * along
    # Strong alignment should not narrow stripes relative to weak alignment.
    weak = rd(pattern="stripes", scale=14, angle=angle, anisotropy=0.25, extent=(192, 192), seed=3)
    edge_strong = np.hypot(gx, gy).mean()
    gyw, gxw = np.gradient(weak)
    edge_weak = np.hypot(gxw, gyw).mean()
    assert 0.75 * edge_weak < edge_strong < 1.35 * edge_weak


def test_cells_pattern_shows_dividing_cells():
    a = rd(pattern="cells", scale=16, progress=0.55, extent=(192, 192), seed=4)
    assert 0.14 < a.mean() < 0.75
    assert a.std() > 0.25


def test_spots_to_maze_mix_transition_is_clean():
    b = dd.Layer(192, 192, density=1.0)
    mix = dd.ramp(kind="linear", like=b).smoothstep(0.25, 0.75)
    a = dd.reaction_diffusion(pattern="spots", pattern2="maze", mix=mix, scale=14, like=b, seed=2).numpy()
    left = a[:, :56].mean()
    mid = a[:, 68:124].mean()
    right = a[:, 136:].mean()
    assert 0.12 < left < right < 0.75
    assert left < mid < right + 0.08


def test_tiles_seamlessly():
    a = rd(pattern="maze", scale=12, tile=True)
    seam = np.abs(a[:, 0] - a[:, -1]).mean()
    step = np.abs(a[:, 50] - a[:, 51]).mean()
    assert seam < step * 3 + 0.05


def test_deterministic_across_threads(deterministic):
    deterministic(
        """
        import numpy as np, doodla as dd
        f = dd.reaction_diffusion(pattern="fingerprint", extent=(120, 120), density=1.0, scale=10)
        a = f.numpy()
        img = dd.Layer.from_numpy(np.dstack([a, a, a, np.ones_like(a)]).astype(np.float32))
        """
    )
