"""Glow: limits on derived work, region renders, motion, and the one-call jobs."""

import time

import numpy as np
import pytest

import doodla as dd


def black(w=128, h=64, density=1.0):
    a = np.zeros((int(round(h * density)), int(round(w * density)), 4), np.float32)
    a[..., 3] = 1
    return dd.Layer.from_numpy(a, density=density)


LINE = np.array([[10, 30.5], [110, 30.5]], np.float32)
PLAIN = dict(dwell=0, glow=0, haze=0, whiten=0)

# ---------------------------------------------------------------------------
# Absurd but valid arguments stay bounded


def test_a_tiny_strobe_does_not_hang_a_short_trail():
    lay = black(32, 32)
    t0 = time.perf_counter()
    lay.light_trail([(10, 10), (12, 10)], strobe=2.0**-26, glow=0)
    assert time.perf_counter() - t0 < 2
    # Finer than a pixel, the blinking shows as a steady, dimmer streak.
    assert lay.numpy()[10, 11, 0] > 0.05


def test_a_dense_laser_fan_on_a_small_canvas_is_bounded():
    lay = black(128, 64)
    t0 = time.perf_counter()
    lay.laser_beams(count=2000, length=50_000, sheet=1, glow=0)
    assert time.perf_counter() - t0 < 10
    assert np.isfinite(lay.numpy()).all()


def test_too_many_targets_are_refused():
    with pytest.raises(ValueError, match="targets"):
        black().laser_beams(targets=np.zeros((300_000, 2), np.float32), glow=0)


def test_an_led_grid_too_large_to_count_is_refused():
    f = dd.Field(np.ones((2, 2), np.float32))
    huge = (0, 0, 4294967296, 4294967296)
    with pytest.raises(ValueError, match="LED"):
        black(32, 32).led_matrix(f, pitch=3, region=huge)
    with pytest.raises(ValueError, match="dots"):
        black(32, 32).flip_dot(f, pitch=4, region=huge)
    # Below a couple of pixels LEDs are not stored one by one: this just draws.
    t0 = time.perf_counter()
    black(32, 32).led_matrix(f, pitch=1, region=huge)
    assert time.perf_counter() - t0 < 1


def test_a_huge_glow_radius_is_refused_not_overflowed():
    lay = dd.Layer(1e-6, 1e-6, density=1e6)
    with pytest.raises(ValueError, match="glow_radius"):
        lay.beam([(0, 0), (1e-6, 0)], width=1e-6, glow_radius=1e6, haze=0)


def test_huge_point_counts_are_refused_and_empty_lines_are_cheap():
    with pytest.raises(ValueError, match="points"):
        black().beam(np.zeros((5_000_000, 2), np.float32), glow=0)
    lay = black()
    t0 = time.perf_counter()
    lay.beam(np.empty((100_000_000, 0, 2), np.float32), glow=0)
    assert time.perf_counter() - t0 < 1


def test_brightness_and_fields_that_are_not_numbers_stay_finite():
    lay = black()
    lay.beam([(10, 30.5, 1.0), (110, 30.5, 1e40)], color="white", width=2.355, **PLAIN)
    assert np.isfinite(lay.numpy()).all()
    lay = black()
    lay.led_matrix(dd.Field(np.full((2, 2), np.nan, np.float32)), pitch=8, glow=0)
    assert np.isfinite(lay.numpy()).all()


# ---------------------------------------------------------------------------
# Correctness


def test_a_one_shot_trace_lights_only_what_the_spot_has_passed():
    kw = dict(color="white", period=1, persistence=10, repeat=False, width=2.355, **PLAIN)
    lay = black()
    lay.beam(LINE, t=0.7, **kw)
    px = lay.numpy()
    assert px[30, 100, 0] < 0.01  # ahead of the spot at x=80
    assert px[30, 70, 0] > 0.4  # just behind it
    lay = black()
    lay.beam(LINE, t=0.4, **kw)
    assert lay.numpy()[30, 40, 0] > 0.6  # the spot passed x=40 moments ago


def test_the_head_follows_the_paths_brightness():
    lay = black()
    pts = np.array([[10, 30.5, 0], [110, 30.5, 0]], np.float32)
    lay.beam(pts, color="white", width=2.5, period=1, persistence=0, repeat=False, t=0.4, dwell=1, glow=0, haze=0,
             whiten=0)
    assert lay.numpy()[..., 0].max() < 0.01


def test_a_sparse_trail_still_cycles_its_colors():
    lay = black()
    lay.light_trail(LINE, colors=["red", "blue"], cycle=100, width=2.355, glow=0, whiten=0)
    row = lay.numpy()[30]
    assert row[70:90, 2].max() > 0.5  # blue halfway along


def test_light_above_one_is_left_alone():
    a = np.zeros((64, 128, 4), np.float32)
    a[..., 1] = 2.0
    a[..., 3] = 1
    lay = dd.Layer.from_numpy(a)
    lay.beam(LINE, color="red", width=2.355, **PLAIN)
    assert np.allclose(lay.numpy()[30, 60, 1], 2.0, atol=1e-3)
    lay = dd.Layer.from_numpy(a)
    lay.neon_tube(np.array([[40, 30], [90, 30]], np.float32), glow=0)
    assert np.allclose(lay.numpy()[5, 5, 1], 2.0, atol=1e-3)


def test_a_transparent_board_leaves_the_layer():
    a = np.ones((32, 32, 4), np.float32)
    lay = dd.Layer.from_numpy(a)
    lay.led_matrix(dd.Field(np.zeros((2, 2), np.float32)), pitch=8, glow=0, unlit=0, board="#00000000")
    assert lay.numpy()[0, 0, 0] > 0.99


def test_a_decimal_point_survives_tight_spacing():
    lay = black(160, 140)
    lay.seven_segment("1.1", x=10, y=10, height=100, spacing=0, slant=0, unlit=0, glow=0, whiten=0)
    assert lay.numpy()[103, 75, 0] > 0.5


def test_light_ops_take_linear():
    lay = black()
    lay.beam(LINE, linear=False, **PLAIN)
    assert lay.numpy()[30, 60, 1] > 0.3


def test_fine_leds_render_at_preview_density_with_the_same_brightness():
    f = dd.Field(np.ones((2, 2), np.float32), extent=(0, 0, 128, 64))
    full = black(128, 64, density=1.0)
    full.led_matrix(f, pitch=2, glow=0, region=(0, 0, 128, 64))
    small = black(128, 64, density=0.25)
    small.led_matrix(f, pitch=2, glow=0, region=(0, 0, 128, 64))
    lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)  # noqa: E731
    a = lin(full.numpy()[8:56, 8:120, 0]).mean()
    b = lin(small.numpy()[2:14, 2:30, 0]).mean()
    assert abs(a - b) < 0.25 * a


def test_flicker_is_the_same_for_equal_times_written_differently():
    kw = dict(color="white", jitter=2, flicker=1, **PLAIN)
    a, b = black(), black()
    a.beam(LINE, t=31 / 60, **kw)
    b.beam(LINE, t=sum([1 / 60] * 31), **kw)
    assert np.abs(a.numpy() - b.numpy()).max() < 0.01


def test_light_trail_draws_over_time_with_period():
    early, late, still = black(), black(), black()
    early.light_trail(LINE, period=2, t=0.5, glow=0)
    late.light_trail(LINE, period=2, t=1.5, glow=0)
    still.light_trail(LINE, glow=0, t=5)
    assert early.numpy()[30, 90, 0] < 0.01 < late.numpy()[30, 90, 0]
    assert still.numpy()[30, 90, 0] > 0.3


# ---------------------------------------------------------------------------
# Region renders match the full render


def _region_matches(prog, region, tol=2e-4):
    full = dd.render(prog, density=1, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=1, region=region, facts=False)
    x, y = int(region[0]), int(region[1])
    want = full[y:y + part.height, x:x + part.width]
    np.testing.assert_allclose(part.numpy(premultiplied=True), want, atol=tol)
    return part


def _prog(draw):
    @dd.program(size=(512, 512))
    def prog(p):
        p.background(0)
        draw(p)

    return prog


REGION_CASES = {
    "beam_wide_glow": lambda p: p.beam([(120, 125), (320, 125)], width=8, glow_radius=100, glow=4, haze=0),
    "beam_haze": lambda p: p.beam([(150, 150), (270, 150)], glow_radius=25, haze=0.5),
    "beam_period": lambda p: p.beam(dd.vector_text("AB", 150, 300, font_size=120), period=1, t=0.4, jitter=1, flicker=0.5),
    "light_trail": lambda p: p.light_trail([(60, 300), (250, 220), (450, 320)], colors=["red", "cyan"], cycle=80,
                                           sparks=40, strobe=30, period=1, t=0.8),
    "laser_default": lambda p: p.laser_beams(count=1, haze=1, glow=0),
    "laser_haze": lambda p: p.laser_beams(center=(214, 450), targets=[(214, 100)], haze=3, haze_scale=90, t=0.1, seed=4),
    "tube_face_graticule": lambda p: p.tube_face(graticule=8),
    "tube_face_raster": lambda p: p.tube_face(raster="scanlines", pitch=6, reflection=0, phosphor="gray"),
    "tube_face_mask": lambda p: p.tube_face(raster="shadow_mask", pitch=5),
    "led_matrix": lambda p: p.led_matrix(dd.Field(np.ones((2, 2), np.float32), extent=(0, 0, 512, 512)), pitch=17),
    "led_ticker": lambda p: p.led_matrix(text="HELLO", region=(0, 200, 512, 90), scroll=10, t=1.3),
    "seven_segment": lambda p: p.seven_segment("12:45"),
    "nixie": lambda p: p.nixie("07"),
    "flip_dot": lambda p: p.flip_dot(dd.Field(np.eye(4, dtype=np.float32), extent=(0, 0, 512, 512)), pitch=21,
                                     levels=0),
    "neon": lambda p: p.neon_tube(dd.vector_text("Hi", 256, 300, font_size=160, align="center", style="script"),
                                  connect=True, supports=120, diameter=14),
    "neon_wide": lambda p: p.neon_tube([(100, 200), (400, 260)], diameter=40, glow_radius=90),
}


@pytest.mark.parametrize("name", sorted(REGION_CASES))
@pytest.mark.parametrize("region", [(180, 120, 48, 48), (200, 210, 40, 40), (300, 380, 64, 40)])
def test_a_region_matches_the_same_crop_of_the_full_render(name, region):
    _region_matches(_prog(REGION_CASES[name]), region)


def test_regions_of_glow_programs_do_not_render_the_whole_document():
    @dd.program(size=(3000, 400))
    def wide(p):
        p.background(0)
        p.beam([(100, 200), (2900, 200)], glow_radius=20, haze=0)

    img = dd.render(wide, density=1, region=(1500, 150, 40, 40))
    assert img.timings.get("region_passes", 1) <= 2
    _region_matches(wide, (1500, 150, 40, 40))


# ---------------------------------------------------------------------------
# Motion: closely spaced times change the picture smoothly


def _steps(draw, times):
    """How much each frame changes from the one before: the mean over the image."""
    frames = []
    for t in times:
        lay = black(160, 100)
        draw(lay, t)
        frames.append(lay.numpy()[..., :3])
    return [float(np.abs(b - a).mean()) for a, b in zip(frames, frames[1:])]


TIMES = [0.3 + k / 240 for k in range(10)]
MOTION = {
    "beam": lambda lay, t: lay.beam(dd.vector_text("AB", 20, 80, font_size=60), period=0.5, persistence=0.2, t=t,
                                    jitter=1, flicker=0.4),
    "light_trail": lambda lay, t: lay.light_trail([(10, 50), (80, 20), (150, 60)], period=1, t=t, sparks=30,
                                                  colors=["red", "yellow"], cycle=60),
    "flip_dot": lambda lay, t: lay.flip_dot(
        dd.Field(np.clip(np.sin(np.linspace(0, 6, 64) + 8 * t) * np.ones((32, 1)), 0, 1).astype(np.float32),
                 extent=(0, 0, 160, 100)), pitch=10, levels=0),
    "neon_flicker": lambda lay, t: lay.neon_tube([(20, 50), (140, 50)], diameter=10, flicker=1, t=t),
}


def _frame(draw, t):
    lay = black(160, 100)
    draw(lay, t)
    return lay.numpy()[..., :3]


@pytest.mark.parametrize("name", sorted(MOTION))
def test_motion_has_no_pops(name):
    draw = MOTION[name]
    # Ten frames a quarter of a 60 fps frame apart, across two frame boundaries: every
    # one differs from the last.
    steps = _steps(draw, TIMES)
    assert min(steps) > 0, steps
    if name != "neon_flicker":
        # Steady motion changes the picture by similar amounts each step. (Flicker picks
        # a new random level every frame, so its rate of change varies by design.)
        assert max(steps) < 2.5 * np.median(steps) + 1e-4, steps
    # Nothing jumps: around frame boundaries and in between, a tiny step in time
    # changes the picture only a tiny bit.
    for t in (18 / 60, 19 / 60, 0.3101, 20 / 60):
        a, b = _frame(draw, t - 1e-5), _frame(draw, t + 1e-5)
        assert np.abs(b - a).max() < 0.02, (t, float(np.abs(b - a).max()))


# ---------------------------------------------------------------------------
# The common jobs are one call each


def test_neon_sign_that_says_text():
    lay = dd.Layer(400, 200, density=1, background=(26, 14, 12))
    lay.neon_tube(text="Open", color="hotpink")
    px = lay.numpy()
    assert px[..., 0].max() > 0.9 and px[5, 5, 0] < 0.4


def test_vector_display_text():
    lay = black(400, 200)
    lay.beam(text="READY")
    assert lay.numpy()[..., 1].max() > 0.8


def test_led_ticker_scrolls():
    a, b = black(400, 90), black(400, 90)
    a.led_matrix(text="HELLO WORLD", scroll=20, t=1.0)
    b.led_matrix(text="HELLO WORLD", scroll=20, t=2.0)
    assert a.numpy()[..., 0].max() > 0.8
    assert not np.array_equal(a.numpy(), b.numpy())


def test_clocks_fit_the_document():
    for op in ("seven_segment", "nixie"):
        lay = black(400, 200)
        getattr(lay, op)("12:45")
        px = lay.numpy()
        assert px[..., 0].max() > 0.8, op
        lit = np.argwhere(px[..., 0] > 0.5)
        assert lit[:, 1].min() > 10 and lit[:, 1].max() < 390, op


def test_oscilloscope_of_a_function():
    lay = black(400, 300)
    lay.oscilloscope(np.sin)
    lay2 = black(400, 300)
    lay2.oscilloscope(lambda s: (np.sin(3 * s), np.sin(2 * s)))
    lay3 = black(400, 300)
    lay3.oscilloscope(lambda x: 1 / x if x else float("nan"), x_range=(-1, 1))
    for lay in (lay, lay2, lay3):
        assert lay.numpy()[..., 1].max() > 0.6


def test_a_disc_turns_through_edge_on_without_a_jump():
    def disc(c):
        lay = black(40, 40)
        lay.flip_dot(dd.Field(np.full((2, 2), c, np.float32), extent=(0, 0, 40, 40)), pitch=36, levels=0, jitter=0)
        return lay.numpy()

    assert np.abs(disc(0.5005) - disc(0.4995)).max() < 0.05
    assert np.abs(disc(1.0) - disc(0.0)).max() > 0.3
