"""Tests for the glow family: beams, light trails, neon tubes and stroke lettering."""

import numpy as np

import doodla as dd


def dark(w=200, h=120, density=1.0, level=0.02):
    a = np.zeros((int(h * density), int(w * density), 4), np.float32)
    a[..., :3] = level
    a[..., 3] = 1
    return dd.Layer.from_numpy(a, density=density)


def test_vector_text_returns_polylines_on_the_baseline():
    lines = dd.vector_text("HI 7", x=10, y=100, font_size=60)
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
    lay2.beam(dd.text_paths("O", 150, 120, font_size=100, align="center"), glow=0)
    assert lay2.numpy()[..., 1].max() > 0.5


def test_beam_decays_over_time():
    pts = np.array([[20, 60], [180, 60]], float)
    early, late = dark(), dark()
    kw = dict(period=1.0, persistence=0.1, repeat=False, glow=0, haze=0)
    early.beam(pts, t=1.0, **kw)
    late.beam(pts, t=1.6, **kw)
    assert early.numpy()[60, 170, 1] > late.numpy()[60, 170, 1] + 0.1


def test_beam_is_deterministic_with_flicker_and_jitter():
    pts = dd.vector_text("ABC", 20, 90, font_size=50)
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
    lay.neon_tube([a, b], connect=True, diameter=12, color="#ff3020")
    px = lay.numpy()
    assert px[50, 75, 0] > 0.8
    # Halfway along the painted-out crossover the tube is dark.
    mid = px[85, 150]
    assert mid[0] < 0.6 and mid[1] < 0.3


def test_neon_tube_with_brightness_zero_is_unlit_glass():
    lay = dark(200, 80, level=0.1)
    lay.neon_tube(np.array([[20, 40], [180, 40]], float), brightness=0, diameter=14)
    px = lay.numpy()
    assert 0.2 < px[40, 100, 0] < 0.8
    assert abs(px[40, 100, 0] - px[40, 100, 2]) < 0.15


def test_led_matrix_shows_a_field_and_a_layer():
    lay = dark(200, 100)
    f = dd.text_field("HI", x=100, y=80, font_size=80, align="center", font="sans", weight=800, like=lay)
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
    a.seven_segment("8", x=60, y=10, height=100, glow=0, unlit=0)
    b.seven_segment("1", x=60, y=10, height=100, glow=0, unlit=0)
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
        lay.beam(dd.vector_text("AB", 150, 140, font_size=90, align="center"), glow=1)
        lay.neon_tube(np.array([[30, 170], [270, 170]], float), diameter=10)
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
        img.beam(dd.vector_text("GLOW", 120, 90, font_size=50, align="center"), jitter=1, flicker=0.5, t=0.3)
        img.neon_tube(dd.vector_text("ON", 120, 150, font_size=40, align="center"), connect=True, supports=40)
        img.laser_beams(count=5, sheet=0.5)
        img.light_trail(np.array([[10, 10], [230, 150]], float), sparks=50)
        img.tube_face(raster="shadow_mask", graticule=6)
        """
    )


def test_glow_scene_matches_golden(golden):
    lay = dark(160, 120, level=0.0)
    lay.beam(dd.vector_text("V", 40, 80, font_size=50), color="#46ff7e")
    lay.neon_tube(np.array([[80, 40], [140, 40], [140, 90]], float), diameter=8, connect=False)
    lay.seven_segment("7", x=90, y=60, height=40, glow=0.5)
    lay.tube_face(reflection=0.3)
    golden(lay, "glow_scene")


def test_vector_text_script_joins_words_and_preserves_block_default():
    block_default = dd.vector_text("pen", x=20, y=100, font_size=60)
    block_explicit = dd.vector_text("pen", x=20, y=100, font_size=60, style="block")
    assert len(block_default) == len(block_explicit)
    for a, b in zip(block_default, block_explicit, strict=True):
        assert np.allclose(a, b)

    script_pen = dd.vector_text("pen", x=20, y=100, font_size=60, style="script")
    assert len(script_pen) == 1, f"expected 'pen' in script to merge into 1 continuous tube, got {len(script_pen)}"
    assert len(script_pen[0]) > 40  # smooth curved polylines, not angular sticks

    script_coffee = dd.vector_text("Coffee", x=20, y=100, font_size=60, style="script")
    assert len(script_coffee) == 2

    # Full alphabet + digits + punctuation parses cleanly without error.
    full = dd.vector_text("AZ az 0123456789 .,!?-&+()/", x=10, y=100, font_size=40, style="script")
    assert len(full) >= 10


def test_neon_tube_connect_has_no_interior_slash_on_E_and_A():
    # On a bright grey ground with glow/spill off, a black crossover slashing across the
    # open counters of 'E' (y=25..115, crossbar at y=70) or 'A' (crossbar at y=85) would
    # darken interior pixels well below the ground level.
    for letter, probe in [("E", (98, 48)), ("E", (98, 92)), ("A", (90, 102))]:
        lay = dark(180, 140, level=0.5)
        lay.neon_tube(
            dd.vector_text(letter, 90, 115, font_size=90, align="center"),
            diameter=8,
            connect=True,
            glow=0,
            spill=0,
            shadow=0,
            supports=0,
        )
        px = lay.numpy()
        # Probe open counter well away from the strokes — must remain near ground level.
        assert px[probe[1], probe[0], 0] > 0.35, f"unexpected dark slash inside {letter} at {probe}: {px[probe[1], probe[0]]}"


def test_neon_tube_accepts_path_and_svg_string():
    lay_path = dark(220, 120, level=0.05)
    p = dd.Path().move_to(20, 60).curve_to(70, 10, 150, 110, 200, 60)
    lay_path.neon_tube(p, color="#ff3060", diameter=10, glow=0.5)
    assert lay_path.numpy()[..., 0].max() > 0.85

    lay_svg = dark(220, 120, level=0.05)
    lay_svg.neon_tube("M 20,60 C 70,10 150,110 200,60", color="#ff3060", diameter=10, glow=0.5)
    assert lay_svg.numpy()[..., 0].max() > 0.85
    assert np.abs(lay_path.numpy() - lay_svg.numpy()).mean() < 0.01


def test_glow_physics_overlap_burns_white_while_halo_keeps_hue():
    lay = dark(200, 200, level=0.0)
    lay.beam(
        [np.array([[20, 100], [180, 100]], float), np.array([[100, 20], [100, 180]], float)],
        color="#ff2010",
        width=4,
        brightness=1.6,
        glow=1.2,
        glow_radius=40,
        whiten=0.9,
    )
    px = lay.numpy()
    cross = px[100, 100]
    single = px[100, 45]
    halo = px[100 - 18, 45]
    # Overlap burns brighter and whiter (higher green/blue) than a single line.
    assert cross[1] > single[1] + 0.08 and cross[2] > single[2] + 0.05
    # Halo keeps the saturated red hue.
    assert halo[0] > 0.10 and halo[0] > halo[1] + 0.08 and halo[0] > halo[2] + 0.08


def test_thin_beams_half_density_matches_full_downsampled():
    def to_linear(arr):
        return np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)

    for kind in ("beam", "light_trail", "laser_beams"):
        lo = dark(200, 200, density=0.5, level=0.0)
        hi = dark(200, 200, density=1.0, level=0.0)
        for lay in (lo, hi):
            if kind == "beam":
                lay.beam(np.array([[20, 100], [180, 100]], float), width=1.2, brightness=0.25, glow=0, haze=0)
            elif kind == "light_trail":
                lay.light_trail(np.array([[20, 100], [180, 100]], float), width=1.2, brightness=0.25, glow=0, wobble=0)
            else:
                lay.laser_beams(center=(100, 195), count=3, spread=0.6, width=1.5, brightness=0.35, glow=0, haze=0.8, sheet=0.0)
        lo_e = float(to_linear(lo.numpy())[..., :3].sum())
        hi_e = float(to_linear(hi.numpy()).reshape(100, 2, 100, 2, 4).mean((1, 3))[..., :3].sum())
        ratio = lo_e / max(hi_e, 1e-6)
        assert 0.88 <= ratio <= 1.15, f"{kind} half/full energy ratio out of range: {ratio:.3f}"


def test_nixie_renders_warm_tubes_and_is_deterministic():
    a, b = dark(320, 180, level=0.01), dark(320, 180, level=0.01)
    for lay in (a, b):
        lay.nixie("23:59", x=160, y=20, height=140, align="center")
    pa = a.numpy()
    assert np.array_equal(pa, b.numpy())
    # Glowing orange cathodes inside the row; far corner stays dark.
    assert pa[40:140, 40:280, 0].max() > 0.9
    orange = (pa[..., 0] > 0.4) & (pa[..., 0] > pa[..., 2] + 0.2)
    assert orange.sum() > 400
    assert pa[2, 2, 0] < 0.15


def test_flip_dot_renders_field_layer_and_mid_flip():
    lay = dark(200, 120, level=0.01)
    f = dd.text_field("HI", x=100, y=95, font_size=85, align="center", font="sans", weight=800, like=lay)
    lay.flip_dot(f, pitch=12, seed=4)
    px = lay.numpy()
    assert px[..., 1].max() > 0.7  # yellow-green flipped front discs
    assert np.median(px[..., 1]) < 0.35  # mostly dark charcoal unflipped discs

    # Determinism with seed + mid-flip continuous levels=0
    m1, m2 = dark(160, 100), dark(160, 100)
    nf = dd.noise(scale=60, seed=1, like=m1)
    m1.flip_dot(nf, pitch=16, levels=0, seed=9)
    m2.flip_dot(nf, pitch=16, levels=0, seed=9)
    assert np.array_equal(m1.numpy(), m2.numpy())

    # Layer color source: left half pure red (flips ON), right half black (stays OFF)
    src = np.zeros((100, 160, 4), np.float32)
    src[..., 3] = 1
    src[:, :80, 0] = 1
    col_lay = dark(160, 100)
    col_lay.flip_dot(dd.Layer.from_numpy(src), pitch=16, seed=2)
    cp = col_lay.numpy()
    assert cp[20:80, 16:64, 0].max() > 0.7 and cp[20:80, 96:144, 0].max() < 0.35

