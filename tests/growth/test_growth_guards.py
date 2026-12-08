"""Arguments that would hang, exhaust memory, panic or return non-finite numbers are
refused with a clear error (or handled), and never take long."""

import time

import numpy as np
import pytest

import doodla as dd


def _quick(fn, limit=5.0):
    t0 = time.perf_counter()
    try:
        return fn()
    finally:
        assert time.perf_counter() - t0 < limit


@pytest.mark.parametrize(
    "call",
    [
        lambda: dd.vine(path=[(0, 0), (64, 0)], spacing=0),
        lambda: dd.vine(path=[(0, 0), (1e9, 0)], spacing=10),
        lambda: dd.wreath(extent=(64, 64), radius=1e6, spacing=1),
        lambda: dd.frost(extent=(64, 64), scale=0),
        lambda: dd.frost(extent=(64, 64), scale=0.001),
        lambda: dd.cracks(extent=(64, 64), cell=0),
        lambda: dd.cracks(extent=(64, 64), cell=0.001),
        lambda: dd.aggregate(extent=(64, 64), radius=0.0001, particles=1),
        lambda: dd.aggregate(extent=(64, 64), radius=1e-8, edge="all"),
        lambda: dd.lsystem(axiom="F" * 2_000_001, plant="custom", iterations=0),
        lambda: dd.lsystem(axiom="F" * 999_999, rules="F=FF", iterations=2),
        lambda: dd.colonize(extent=(500, 500), start=(250, 480), spacing=0.1),
        lambda: dd.colonize(start=(0, 0), along=[(0, 0), (100, 0)], band=1_000_000, spacing=0.01),
        lambda: dd.reaction_diffusion(extent=(64, 64), scale=0.01, steps=200_000),
        lambda: dd.reaction_diffusion(extent=(64, 64), grow_from=np.full((1_000_001, 2), -1.0, np.float32)),
        lambda: dd.differential_growth(extent=(64, 64), shape=[(0, 32), (63, 32)], closed=False, spacing=0.1,
                                       max_points=100, progress=0),
        lambda: dd.lightning(start=(0, 0), end=(1e39, 0), branches=0, jagged=0),
    ],
)
def test_absurd_work_is_refused(call):
    with pytest.raises(ValueError):
        _quick(call)


def test_a_huge_lsystem_is_bounded_and_smoothed_less():
    lines = _quick(lambda: dd.lsystem(axiom="F" * 999_999, rules="F=FF", iterations=1, smooth=5), 20.0)
    assert sum(len(l) for l in lines) <= 8_000_000


def test_huge_turns_stay_finite():
    lines = dd.lsystem(axiom="F++F", plant="custom", iterations=0, angle=1e308, jitter=0, smooth=0)
    assert all(np.isfinite(l).all() for l in lines)


def test_empty_fields_are_refused_not_panics():
    f = dd.Field(np.empty((0, 32), np.float32), extent=(0, 0, 32, 32))
    for call in (lambda: dd.reaction_diffusion(extent=(32, 32), inside=f, steps=1),
                 lambda: dd.reaction_diffusion(extent=(32, 32), grow_from=f, steps=1),
                 lambda: dd.reaction_diffusion(extent=(32, 32), scale=f, steps=1),
                 lambda: dd.tree(extent=(32, 32), crown=f),
                 lambda: dd.frost(extent=(32, 32), inside=f)):
        with pytest.raises(ValueError, match="empty"):
            call()


def test_far_apart_points_do_not_overflow_the_grids():
    lines = _quick(lambda: dd.colonize(start=(0, 1e20), toward=[(1e20, 0)], spacing=1))
    assert all(np.isfinite(l).all() for l in lines)
    lines = _quick(lambda: dd.differential_growth(extent=(32, 32), shape=[[(0, 0), (1, 0)], [(1e26, 1e26), (1e26, 1e26)]],
                                                  spacing=1, steps=1))
    assert all(np.isfinite(l).all() for l in lines)


def test_differential_growth_keeps_to_its_point_budget():
    for t in (0.3, 1.0):
        lines = dd.differential_growth(extent=(200, 200), max_points=300, steps=400, progress=t, seed=1)
        assert sum(len(l) - 1 for l in lines) <= 300


def test_aggregation_stops_when_nothing_can_stick():
    empty = dd.Field(np.zeros((8, 8), np.float32), extent=(0, 0, 64, 64))
    lines = _quick(lambda: dd.aggregate(extent=(64, 64), inside=empty, particles=200_000, start=(32, 32)))
    assert len(lines) <= 1


def test_aggregation_shows_nothing_at_t_zero():
    assert dd.aggregate(extent=(100, 100), particles=1, seed=2, smooth=0, progress=0) == []
    assert len(dd.aggregate(extent=(100, 100), particles=1, seed=2, smooth=0, progress=1)) == 1


def test_vine_grows_along_every_subpath_of_a_path():
    path = dd.Path()
    path.move_to(10, 10)
    path.line_to(40, 40)
    path.move_to(50, 50)
    path.line_to(90, 90)
    lines = dd.vine(path=path, extent=(100, 100), spacing=12, seed=1)
    pts = np.concatenate([np.asarray(l)[:, :2] for l in lines])
    assert pts[:, 0].min() < 20 and pts[:, 0].max() > 80


def test_branches_do_not_step_across_an_obstacle():
    wall = [(54, 45), (56, 45), (56, 55), (54, 55)]
    lines = dd.colonize(start=(50, 50), toward=[(150, 50)], spacing=20, direction=0, wander=0, smooth=0, avoid=wall)
    for l in lines:
        a = np.asarray(l)[:, :2]
        for p, q in zip(a[:-1], a[1:]):
            # No segment crosses x = 55 inside the wall's height.
            if (p[0] - 55) * (q[0] - 55) < 0:
                y = p[1] + (q[1] - p[1]) * (55 - p[0]) / (q[0] - p[0])
                assert not 45 <= y <= 55


def test_default_leaves_keep_their_document_size_at_any_density():
    line = [np.array([[10, 10, 0.1], [30, 30, 0.1]], np.float32)]
    areas = []
    for d in (1.0, 4.0):
        layer = dd.Layer(64, 64, density=d)
        layer.draw_branches(line, color="transparent", leaves=1, variety=0, leaf_color="black")
        areas.append(layer.numpy()[..., 3].sum() / d**2)
    assert areas[1] == pytest.approx(areas[0], rel=0.2)
