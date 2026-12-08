"""Edge cases: exact distances, absurd sizes refused quickly, and degenerate inputs."""

import math
import time

import numpy as np
import pytest

import doodla as dd


def _sample(f, x, y):
    """The value of a density-1 field at document position (x, y)."""
    ex, ey, _, _ = f.extent
    return float(f.numpy()[int(y - ey), int(x - ex)])


# Distances


def test_polyline_distance_sees_segments_sharing_a_pixel():
    d = dd.distance([[(0.1, 0.1), (0.2, 0.1)], [(0.4, 0.5), (0.6, 0.5)]], extent=(3, 3))
    assert d.numpy()[0, 0] == pytest.approx(0.0, abs=1e-6)


def test_polyline_distance_crop_matches_whole():
    lines = [[(4, 0), (4, 3)], [(8, 0), (8, 3)]]
    whole = dd.distance(lines, extent=(10, 3))
    layer = dd.Layer.from_numpy(np.zeros((3, 4, 4), np.float32))
    from doodla import _native

    _native.set_origin(layer, 5, 0)
    part = dd.distance(lines, like=layer)
    assert np.allclose(part.numpy(), whole.numpy()[:, 5:9])
    assert part.numpy()[1, 0] == pytest.approx(1.5)


def test_huge_off_canvas_segment_is_quick():
    t = time.perf_counter()
    d = dd.distance([(-1e12, -1), (1e12, -1)], extent=(1, 1))
    assert time.perf_counter() - t < 1.0
    assert d.numpy()[0, 0] == pytest.approx(1.5)


def test_raster_distance_crop_matches_whole():
    a = np.zeros((100, 100, 4), np.float32)
    a[35:65, 35:65, 3] = 1
    src = dd.Layer.from_numpy(a)
    whole = dd.distance(src, signed=True, extent=(100, 100))
    assert whole.numpy()[50, 50] == pytest.approx(-14.5, abs=1e-4)
    from doodla import _native

    target = dd.Layer.from_numpy(np.zeros((20, 20, 4), np.float32))
    _native.set_origin(target, 40, 40)
    part = dd.distance(src, signed=True, like=target)
    assert np.allclose(part.numpy(), whole.numpy()[40:60, 40:60], atol=1e-5)


def test_raster_distance_is_measured_to_the_edge_not_between_centers():
    a = np.zeros((4, 4, 4), np.float32)
    a[1, 1, 3] = 1
    d = dd.distance(dd.Layer.from_numpy(a), extent=(4, 4))
    assert d.numpy()[0, 0] == pytest.approx(math.sqrt(0.5), abs=1e-4)
    # A soft ramp crosses half alpha halfway between the samples either side of it.
    b = np.zeros((3, 6, 4), np.float32)
    b[:, :, 3] = [1, 1, 0.75, 0.25, 0, 0]
    d = dd.distance(dd.Layer.from_numpy(b), signed=True, extent=(6, 3))
    assert np.allclose(d.numpy()[1, 2:4], [-0.5, 0.5], atol=1e-4)
    f = dd.Field(np.array([[0.75, 0.25]], np.float32), extent=(0, 0, 2, 1))
    d = dd.distance(f, signed=True, extent=(2, 1))
    assert np.allclose(d.numpy()[0], [-0.5, 0.5], atol=1e-4)


def test_raster_distance_picks_the_nearest_site_on_wide_rows():
    a = np.zeros((5, 4200, 4), np.float32)
    a[1, 4096, 3] = 1
    a[2, 4098, 3] = 1
    d = dd.distance(dd.Layer.from_numpy(a), extent=(4200, 5))
    # The pixel square at column 4098, row 2 is 1.5 away from the center of (4098, 0).
    assert d.numpy()[0, 4098] == pytest.approx(1.5, abs=1e-4)


def test_empty_polyline_batch_is_no_shape():
    d = dd.distance(np.empty((1, 0, 2), np.float32), extent=(4, 4))
    assert np.all(d.numpy() > 1e9)


def test_non_finite_coordinates_are_refused():
    with pytest.raises(ValueError):
        dd.delaunay([(0, 0), (1, 0), (0, 1), (float("nan"), 3)])
    with pytest.raises(ValueError):
        dd.voronoi(np.array([(0, 0), (1, np.inf)], np.float32), extent=(10, 10))


# Absurd sizes are refused before allocating


def test_trace_refuses_absurd_point_counts():
    flow = dd.direction_flow(extent=(2, 2))
    with pytest.raises(ValueError):
        flow.trace([(1, 1)], length=1e9, step=1e-6)


def test_thin_poisson_region_is_refused():
    with pytest.raises(ValueError):
        dd.scatter(extent=(1, 1), region=(0, 0, 1e12, 1e-12), spacing=1)


def test_symmetry_copy_count_cannot_overflow():
    with pytest.raises(ValueError):
        dd.symmetry("pm", cell=1, region=(0, 0, 4294967293, 4294967293))


# Points and structure


def test_poisson_fills_a_tiny_region():
    for seed in range(10):
        pts = dd.scatter(extent=(1, 1), region=(0, 0, 0.1, 0.1), spacing=10, seed=seed)
        assert len(pts) == 1


def test_poisson_disks_do_not_overlap_after_rounding():
    pts = dd.scatter(extent=(1, 1), region=(1e8, 0, 20, 4), spacing=1, seed=1).astype(np.float64)
    for i in range(len(pts)):
        for j in range(i):
            d = math.hypot(pts[i, 0] - pts[j, 0], pts[i, 1] - pts[j, 1])
            assert d >= pts[i, 2] + pts[j, 2] - 1e-9


def test_circle_packing_respects_a_one_sample_hole():
    m = np.ones((100, 100), np.float32)
    m[50, 50] = 0
    circles = dd.pack_circles(mask=dd.Field(m, extent=(0, 0, 100, 100)), like=dd.Layer(100, 100),
                              min_radius=10, max_radius=50, seed=1)
    for x, y, r in circles:
        assert math.hypot(x - 50.5, y - 50.5) >= r - 0.5


def test_duplicate_voronoi_sites_own_nothing():
    cells = dd.voronoi([(2, 2), (8, 2), (2, 8), (2, 2)], extent=(10, 10))
    assert len(cells) == 4 and len(cells[3]) == 0

    def area(p):
        return 0.5 * abs(sum(p[k, 0] * p[(k + 1) % len(p), 1] - p[(k + 1) % len(p), 0] * p[k, 1]
                             for k in range(len(p))))

    assert sum(area(c) for c in cells[:3]) == pytest.approx(100.0)
    for c in cells[:3]:
        steps = np.diff(np.vstack([c, c[:1]]), axis=0)
        assert np.all(np.hypot(steps[:, 0], steps[:, 1]) > 1e-9)


def test_open_path_keeps_its_way_back():
    out = dd.along_path([(0, 0), (10, 0), (0, 0)], spacing=5, closed=False)
    xs = sorted(round(float(t[4]), 6) for t in out["transforms"])
    assert len(out["transforms"]) == 4 and xs == [2.5, 2.5, 7.5, 7.5]


def test_streamline_does_not_go_round_twice():
    n = 100
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
    fx = dd.Field(np.ascontiguousarray(50 - ys), extent=(0, 0, n, n))
    fy = dd.Field(np.ascontiguousarray(xs - 50), extent=(0, 0, n, n))
    lines = dd.flow_from_fields(fx, fy).streamlines(spacing=10, seed=1)
    for line in lines:
        a = np.unwrap(np.arctan2(line[:, 1] - 50, line[:, 0] - 50))
        assert abs(a[-1] - a[0]) < 2 * math.pi + 0.5
