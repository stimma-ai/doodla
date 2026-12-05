"""Tests for the glow family: beams, light trails, neon tubes and stroke lettering."""

import numpy as np

import doodla as dd


def dark(w=200, h=120, density=1.0, level=0.02):
    a = np.zeros((int(h * density), int(w * density), 4), np.float32)
    a[..., :3] = level
    a[..., 3] = 1
    return dd.Layer.from_numpy(a, density=density)


def test_vector_text_returns_polylines_on_the_baseline():
    lines = dd.vector_text("HI 7", x=10, y=100, size=60)
    assert len(lines) >= 4
    pts = np.concatenate(lines)
    assert pts.shape[1] == 2
    assert abs(pts[:, 1].max() - 100) < 1e-3 and abs(pts[:, 1].min() - 40) < 1e-3


def test_beam_lights_the_path_in_its_color():
    lay = dark()
    lay.beam(np.array([[20, 60], [180, 60]], float), color="#40ff70", glow=0.5)
    px = lay.numpy()
    assert px[60, 100, 1] > 0.6 and px[60, 100, 1] > px[60, 100, 0]
    assert px[5, 100, 1] < 0.2


def test_beam_accepts_paths_and_outlines():
    lay = dark(300, 160)
    path = dd.Path().move_to(20, 20).line_to(280, 140)
    lay.beam(path, glow=0)
    assert lay.numpy()[80, 150, 1] > 0.3
    lay2 = dark(300, 160)
    lay2.beam(dd.text_paths("O", 150, 120, size=100, align="center"), glow=0)
    assert lay2.numpy()[..., 1].max() > 0.5


def test_beam_decays_over_time():
    pts = np.array([[20, 60], [180, 60]], float)
    early, late = dark(), dark()
    kw = dict(period=1.0, persistence=0.1, repeat=False, glow=0, haze=0)
    early.beam(pts, t=1.0, **kw)
    late.beam(pts, t=1.6, **kw)
    assert early.numpy()[60, 170, 1] > late.numpy()[60, 170, 1] + 0.1


def test_beam_is_deterministic_with_flicker_and_jitter():
    pts = dd.vector_text("ABC", 20, 90, size=50)
    a, b = dark(), dark()
    for lay in (a, b):
        lay.beam(pts, jitter=1.5, flicker=0.7, t=0.37, seed=4)
    assert np.array_equal(a.numpy(), b.numpy())


def test_light_trail_cycles_colors():
    lay = dark(400, 100)
    x = np.linspace(20, 380, 200)
    lay.light_trail(np.stack([x, np.full_like(x, 50)], 1), colors=["red", "blue"], cycle=360, width=6, glow=0)
    px = lay.numpy()
    assert px[50, 60, 0] > px[50, 60, 2]
    assert px[50, 300, 2] > px[50, 300, 0]


def test_neon_tube_glows_and_paints_out_crossovers():
    lay = dark(300, 160, level=0.15)
    a = np.array([[30, 50], [120, 50]], float)
    b = np.array([[180, 120], [270, 120]], float)
    lay.neon_tube([a, b], connect=True, width=12, color="#ff3020")
    px = lay.numpy()
    assert px[50, 75, 0] > 0.8
    # Halfway along the painted-out crossover the tube is dark.
    mid = px[85, 150]
    assert mid[0] < 0.6 and mid[1] < 0.3


def test_neon_tube_with_brightness_zero_is_unlit_glass():
    lay = dark(200, 80, level=0.1)
    lay.neon_tube(np.array([[20, 40], [180, 40]], float), brightness=0, width=14)
    px = lay.numpy()
    assert 0.2 < px[40, 100, 0] < 0.8
    assert abs(px[40, 100, 0] - px[40, 100, 2]) < 0.15
