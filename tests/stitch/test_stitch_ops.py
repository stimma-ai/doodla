"""Stitching: cloth, embroidery, cross-stitch, appliqué and seams."""

import numpy as np
import pytest

import doodla as dd


def _white(n=160):
    return dd.Layer.from_numpy(np.ones((n, n, 4), np.float32))


def _square(a, b):
    return np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)


@pytest.mark.parametrize("kind", ["linen", "cotton", "aida", "denim", "canvas", "felt", "silk"])
def test_cloth_covers_the_layer_with_texture(kind):
    lay = dd.Layer.from_numpy(np.zeros((128, 128, 4), np.float32), density=4)
    lay.fabric(kind)
    px = lay.numpy()
    assert px[..., 3].min() == 1.0
    assert px[..., :3].std() > 0.004


def test_denim_is_blue_and_white_threads():
    lay = dd.Layer.from_numpy(np.zeros((128, 128, 4), np.float32), density=6)
    lay.fabric("denim")
    px = lay.numpy()
    assert px[..., 2].mean() > px[..., 0].mean() + 0.1


def test_satin_covers_its_shape_and_nothing_else():
    lay = _white()
    lay.embroider(_square(40, 120), color="#2040c0")
    px = lay.numpy()
    inside = px[60:100, 60:100]
    assert (inside[..., 2] > inside[..., 0] + 0.15).mean() > 0.9
    assert px[5:20, 5:20, 0].min() > 0.95


@pytest.mark.parametrize("stitch", ["running", "back", "stem", "chain", "french_knot"])
def test_line_stitches_follow_the_line(stitch):
    lay = _white()
    lay.embroider([[20, 80], [140, 80]], stitch=stitch, color="#a02020")
    px = lay.numpy()
    red = (px[..., 0] > px[..., 1] + 0.2)
    ys = np.nonzero(red)[0]
    assert len(ys) > 20
    assert abs(ys.mean() - 80) < 6


def test_running_stitch_leaves_gaps_backstitch_does_not():
    run = _white(200)
    run.embroider([[10, 100], [190, 100]], stitch="running", color="black", thread_width=4)
    back = _white(200)
    back.embroider([[10, 100], [190, 100]], stitch="back", color="black", thread_width=4)
    thread_run = (run.numpy()[100, 20:180, 0] < 0.35).mean()
    thread_back = (back.numpy()[100, 20:180, 0] < 0.35).mean()
    assert thread_back > thread_run + 0.15


def test_cross_stitch_leaves_background_unstitched():
    a = np.ones((200, 200, 4), np.float32)
    a[..., :3] = (0.953, 0.937, 0.894)  # the default aida color
    a[60:140, 60:140, :3] = (0.8, 0.1, 0.1)
    src = dd.Layer.from_numpy(a)
    lay = _white(200)
    lay.cross_stitch(src, count=20, colors=4)
    px = lay.numpy()
    assert px[100, 100, 0] > px[100, 100, 1] + 0.2
    assert abs(px[20, 20, 0] - px[20, 20, 1]) < 0.12


def test_applique_patch_sits_inside_its_outline():
    lay = _white()
    lay.applique(_square(40, 120), color="#2a8a3a", edge="turned")
    px = lay.numpy()
    assert px[80, 80, 1] > px[80, 80, 0] + 0.15
    assert px[10, 10, 1] < 1.01 and abs(px[10, 10, 1] - px[10, 10, 0]) < 0.05


def test_a_seam_changes_the_cloth_along_its_path():
    lay = dd.Layer.from_numpy(np.zeros((160, 160, 4), np.float32), density=2)
    lay.fabric("linen")
    before = lay.numpy().copy()
    lay.seam([[0, 40], [80, 40]], style="topstitch")
    diff = np.abs(lay.numpy() - before).max(-1)
    assert diff[60:100].max() > 0.1
    assert diff[140:].max() < 0.02


def test_stitching_is_deterministic(deterministic):
    deterministic("import numpy as np, doodla as dd; img = dd.Layer.from_numpy(np.ones((120, 120, 4), np.float32)); "
                  "img.fabric('aida'); img.embroider([[[10, 10], [100, 20], [60, 100]]]); "
                  "img.seam([[0, 60], [120, 60]], style='zigzag')")


@dd.program(size=(160, 160))
def sampler(p, seed: int = 1):
    p.fabric("linen")
    p.embroider([[[30, 30], [130, 40], [90, 130]]], color="#b03040")
    p.embroider([[20, 145], [140, 140]], stitch="stem")


def test_a_region_matches_the_full_render():
    full = dd.render(sampler, density=1, facts=False).numpy()
    part = dd.render(sampler, density=1, region=(40, 50, 60, 60), facts=False).numpy()
    np.testing.assert_allclose(part, full[50:110, 40:100], atol=2e-3)


def test_looks_the_same_at_twice_the_density():
    lo = dd.render(sampler, density=1, facts=False).numpy()[..., :3]
    hi = dd.render(sampler, density=2, facts=False).numpy()[..., :3]
    down = hi.reshape(160, 2, 160, 2, 3).mean(axis=(1, 3))
    assert np.abs(lo - down).mean() < 0.04


def test_absurd_stitch_counts_are_refused():
    lay = _white(32)
    with pytest.raises(ValueError):
        lay.embroider([[0, 0], [1e7, 0]], stitch="running", stitch_length=1e-3)
