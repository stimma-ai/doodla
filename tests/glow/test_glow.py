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


def test_led_matrix_shows_a_field_and_a_layer():
    lay = dark(200, 100)
    f = dd.text_field("HI", x=100, y=80, size=80, align="center", font="sans", weight=800, like=lay)
    lay.led_matrix(f, pitch=6, color="#ff3020", glow=0)
    px = lay.numpy()
    assert px[..., 0].max() > 0.8
    photo = dark(200, 100)
    src = np.zeros((100, 200, 4), np.float32)
    src[..., 3] = 1
    src[:, :100, 2] = 1
    photo.led_matrix(dd.Layer.from_numpy(src), pitch=10, glow=0)
    p = photo.numpy()
    assert p[45, 45, 2] > 0.7 and p[45, 145, 2] < 0.3


def test_seven_segment_eight_lights_more_than_one():
    a, b = dark(), dark()
    a.seven_segment("8", x=60, y=10, size=100, glow=0, unlit=0)
    b.seven_segment("1", x=60, y=10, size=100, glow=0, unlit=0)
    lit_a = (a.numpy()[..., 0] > 0.5).sum()
    lit_b = (b.numpy()[..., 0] > 0.5).sum()
    assert lit_b > 0 and lit_a > 2.5 * lit_b


def test_laser_beams_need_haze_to_show():
    clear, hazy = dark(200, 200), dark(200, 200)
    clear.laser_beams(count=3, haze=0.0, glow=0)
    hazy.laser_beams(count=3, haze=1.2, glow=0)
    assert hazy.numpy()[..., 1].sum() > 2 * clear.numpy()[..., 1].sum()


def test_tube_face_adds_a_bezel_and_graticule():
    lay = dark(200, 160, level=0.0)
    lay.tube_face(bezel=12, graticule=8, reflection=0)
    px = lay.numpy()
    face = px[20:140, 20:180, 1]
    assert face.max() > 0.15  # graticule lines
    assert px[80, 4, 1] < 0.2  # bezel


def test_preview_matches_a_downsampled_final():
    def draw(density):
        lay = dark(300, 200, density=density)
        lay.beam(dd.vector_text("AB", 150, 140, size=90, align="center"), glow=1)
        lay.neon_tube(np.array([[30, 170], [270, 170]], float), width=10)
        return lay.numpy()

    lo = draw(1.0)
    hi = draw(4.0)
    down = hi.reshape(lo.shape[0], 4, lo.shape[1], 4, 4).mean((1, 3))
    assert np.abs(lo - down).mean() < 0.02


def test_glow_is_deterministic_across_threads(deterministic):
    deterministic(
        """
        import numpy as np, doodla as dd
        a = np.zeros((160, 240, 4), np.float32); a[..., 3] = 1
        img = dd.Layer.from_numpy(a)
        img.beam(dd.vector_text("GLOW", 120, 90, size=50, align="center"), jitter=1, flicker=0.5, t=0.3)
        img.neon_tube(dd.vector_text("ON", 120, 150, size=40, align="center"), connect=True, supports=40)
        img.laser_beams(count=5, sheet=0.5)
        img.light_trail(np.array([[10, 10], [230, 150]], float), sparks=50)
        img.tube_face(raster="shadow_mask", graticule=6)
        """
    )


def test_glow_scene_matches_golden(golden):
    lay = dark(160, 120, level=0.0)
    lay.beam(dd.vector_text("V", 40, 80, size=50), color="#46ff7e")
    lay.neon_tube(np.array([[80, 40], [140, 40], [140, 90]], float), width=8, connect=False)
    lay.seven_segment("7", x=90, y=60, size=40, glow=0.5)
    lay.tube_face(reflection=0.3)
    golden(lay, "glow_scene")
