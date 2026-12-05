"""Bounded work, clean errors and faithful tone at the edges of the engrave ops."""

import time

import numpy as np
import pytest

import doodla as dd


def flat(v, n=192):
    return dd.Field(np.full((32, 32), v, np.float32), extent=(0.0, 0.0, float(n), float(n)))


def coverage(layer, margin=24):
    return 1.0 - layer.numpy()[margin:-margin, margin:-margin, 0]


def paper(n=192, density=1.0):
    return dd.Layer(n, n, background="white", density=density)


# ---------------------------------------------------------------------------
# Absurd requests are refused quickly instead of exhausting memory or time.


@pytest.mark.parametrize(
    "kw",
    [
        dict(radius=1e7, size=0.001, width=0.0001, count=400),
        dict(shape="band", rect=(0, 20, 120, 20), width=0.0001, count=400, waves=500),
        dict(shape="frame", size=0.001, width=0.0001, count=400, waves=500),
        dict(shape="certificate", size=0.001, width=0.0001, count=400, waves=500),
    ],
)
def test_guilloche_geometry_stays_bounded(kw):
    """Either a clear error, or a curve sampled only as finely as it can be seen."""
    t = time.perf_counter()
    try:
        paths = dd.Layer(128, 128).guilloche(paths=True, **kw)
    except ValueError as e:
        assert "guilloche" in str(e)
    else:
        assert sum(len(p) for p in paths) <= 12_000_000
    assert time.perf_counter() - t < 3.0


def test_line_screen_refuses_waves_finer_than_any_render():
    with pytest.raises(ValueError, match="too fine"):
        dd.Layer(1024, 1024).line_screen(flat(0.0, 1024), modulate="wave", spacing=128, wavelength=0.001)


@pytest.mark.parametrize("layout", ["circles", "spiral"])
def test_rings_far_from_the_layer_trace_only_what_shows(layout):
    t = time.perf_counter()
    layer = dd.Layer(64, 64, background="white")
    layer.line_screen(flat(1.0, 64), layout=layout, center=(1e7, 32), spacing=4, color="black")
    assert time.perf_counter() - t < 2.0
    # A solid-dark source still draws its (nearly straight) lines.
    assert coverage(layer, 8).mean() > 0.5


def test_lozenges_on_a_long_thin_layer_are_bounded():
    t = time.perf_counter()
    layer = dd.Layer(16384, 1, background="white")
    layer.engrave(flat(0.5, 16384), lines="parallel", angle=np.pi / 4, cross=np.pi / 2, layers=2, dots=1,
                  spacing=0.25)
    assert time.perf_counter() - t < 5.0


def test_huge_smoothing_costs_nothing_extra():
    t = time.perf_counter()
    dd.Layer(64, 64, background="white").engrave(flat(0.5, 64), smooth=1e7)
    dd.Layer(64, 64, background="white").pen_ink(flat(0.5, 64), style="contour", smooth=1e7)
    assert time.perf_counter() - t < 2.0


def test_scribble_work_is_bounded_on_a_black_layer():
    t = time.perf_counter()
    layer = dd.Layer(512, 512, background="white")
    with pytest.raises(ValueError, match="scribble points"):
        layer.pen_ink(flat(1.0, 512), style="scribble", angle=0, jitter=0, weight=0.02, spacing=0.4, outline=0)
    assert time.perf_counter() - t < 2.0


def test_ink_lines_refuses_paths_that_cross_every_band_a_million_times():
    paths = np.zeros((1_100_001, 2), np.float32)
    paths[1::2, 1] = 4096
    t = time.perf_counter()
    with pytest.raises(ValueError, match="line work.*exceeds the limit"):
        dd.Layer(1, 4096).ink_lines(paths)
    assert time.perf_counter() - t < 10.0


def test_long_diagonal_lines_draw_in_time():
    n = 2048
    paths = [np.array([[0, k * 8, 1.0], [n, k * 8 + n, 1.0]], np.float32) for k in range(-256, 256)]
    t = time.perf_counter()
    dd.Layer(n, n, background="white").ink_lines(paths)
    assert time.perf_counter() - t < 2.0


def test_empty_sources_are_a_clear_error():
    empty = dd.Field(np.empty((0, 64), np.float32), extent=(0, 0, 64, 64))
    for op in ("engrave", "pen_ink", "stipple", "carve", "line_screen"):
        with pytest.raises(ValueError, match="empty"):
            getattr(dd.Layer(64, 64), op)(empty)


def test_a_missing_sample_in_the_source_leaves_no_hole():
    clean = np.full((32, 32), 0.5, np.float32)
    holed = clean.copy()
    holed[16, 16] = np.nan
    out = []
    for a in (clean, holed):
        layer = dd.Layer(64, 64, background="white")
        layer.engrave(dd.Field(a, extent=(0, 0, 64, 64)), spacing=8, lines="parallel")
        out.append(layer.numpy())
    assert np.isfinite(out[1]).all()
    assert np.abs(out[0] - out[1]).max() < 0.05


def test_paths_too_far_away_for_float32_are_an_error():
    with pytest.raises(ValueError, match="float32"):
        dd.Layer(64, 64).guilloche(center=(1e40, 1e40), radius=30, paths=True)


# ---------------------------------------------------------------------------
# Region renders and path replay.


def _region_probe(call, size=320, region=(84, 100, 112, 104)):
    @dd.program(size=(size, size))
    def prog(p, seed: int = 7):
        p.background(255)
        call(p)

    full = dd.render(prog, density=1.0, facts=False).numpy()
    x, y, w, h = region
    crop = dd.render(prog, density=1.0, region=region, facts=False).numpy()
    return np.abs(crop - full[y:y + h, x:x + w]).max()


_F85 = flat(0.85, 320)
_RAMP = np.linspace(0, 1, 320, dtype=np.float32)[None, :].repeat(320, 0)
_RAMP_LAYER = dd.Layer.from_numpy(np.stack([_RAMP] * 3 + [np.ones_like(_RAMP)], -1))


@pytest.mark.parametrize(
    "call",
    [
        lambda p: p.engrave(_F85, spacing=8),
        lambda p: p.engrave(_F85, spacing=8, lines="concentric", layers=1),
        lambda p: p.engrave(_F85, spacing=8, lines="parallel", wave=2.0, wavelength=12),
        lambda p: p.engrave(_F85, spacing=8, lines="parallel", layers=2, dots=1),
        lambda p: p.pen_ink(_F85, spacing=8),
        lambda p: p.pen_ink(_F85, spacing=8, style="scribble"),
        lambda p: p.line_screen(_F85, spacing=8, layout="spiral"),
        lambda p: p.line_screen(_F85, spacing=8, modulate="displace", amplitude=4),
        lambda p: p.line_screen(_F85, spacing=8, layout="circles", center=(1000, -400)),
        lambda p: p.stipple(_F85, spacing=7, seed=7),
        lambda p: p.guilloche(radius=60),
        lambda p: p.guilloche(shape="certificate", size=30),
        lambda p: p.engrave(_RAMP_LAYER, lines="parallel", spacing=8, angle=0.31, layers=1),
    ],
)
def test_region_matches_the_same_crop_of_the_full_render(call):
    assert _region_probe(call) < 1e-4


@pytest.mark.parametrize(("spacing", "layers"), [(4, 1), (1, 1), (6, 2)])
def test_ink_lines_with_the_spacing_replays_one_set_exactly(spacing, layers):
    kw = dict(lines="parallel", angle=0.31, color="black", spacing=spacing, layers=layers, cross=0.0)
    a = paper()
    a.engrave(flat(0.85), **kw)
    b = paper()
    b.ink_lines(paper().engrave(flat(0.85), paths=True, **kw), color="black", spacing=spacing)
    assert np.abs(a.numpy() - b.numpy()).max() < 1e-4


def test_ink_lines_groups_layer_like_films():
    h = np.array([[0, 16, 0.5], [32, 16, 0.5]], np.float32)
    v = np.array([[16, 0, 0.5], [16, 32, 0.5]], np.float32)
    one = dd.Layer(32, 32, background="white")
    one.ink_lines([h, v], color="black")
    two = dd.Layer(32, 32, background="white")
    two.ink_lines([[h], [v]], color="black")
    # Where two faint lines cross, separate films build up more ink than one.
    assert two.numpy()[16, 16, 0] < one.numpy()[16, 16, 0] - 0.1
    assert np.abs(two.numpy()[4, 16] - one.numpy()[4, 16]).max() < 1e-6


# ---------------------------------------------------------------------------
# Tone across the range and the density.


def test_a_screen_just_above_nyquist_does_not_beat():
    layer = paper()
    layer.engrave(flat(0.5), lines="parallel", layers=1, angle=0, spacing=1.95, color="black")
    c = coverage(layer)
    assert abs(c.mean() - 0.5) < 0.03
    assert c.std() < 0.04


def test_wavy_lines_wave_even_when_the_wavelength_is_short():
    paths = dd.Layer(96, 96).engrave(flat(0.5, 96), lines="parallel", angle=0, layers=1, spacing=6, wave=0.75,
                                     wavelength=2, paths=True)
    long = [p for p in paths if len(p) > 20]
    assert long
    swing = max(np.ptp(p[:, 1]) for p in long)
    assert swing > 8.0  # 2 x 4.5 units, less the sampling


def test_guilloche_geometry_does_not_depend_on_density():
    kw = dict(shape="band", rect=(0, 20, 240, 20), width=0.1, waves=500, paths=True)
    lo = dd.Layer(240, 80, density=1.0).guilloche(**kw)
    hi = dd.Layer(240, 80, density=4.0).guilloche(**kw)
    assert [len(p) for p in lo] == [len(p) for p in hi]
    assert max(np.abs(a - b).max() for a, b in zip(lo, hi)) < 1e-4


@pytest.mark.parametrize(
    ("kw", "tone"),
    [
        (dict(layers=1), 0.03),
        (dict(layers=1, dots=1.0), 0.5),
        (dict(layers=2, dots=1.0), 0.4),
        (dict(layers=2, cross=0.0), 0.7),
        (dict(layers=3, cross=np.pi / 2), 0.8),
    ],
)
def test_engraving_reproduces_flat_tones_with_every_pattern(kw, tone):
    layer = paper()
    layer.engrave(flat(tone), lines="parallel", angle=0, spacing=6, color="black", **kw)
    assert abs(coverage(layer).mean() - tone) < max(0.05, 0.25 * tone)


@pytest.mark.parametrize(("tone", "spacing", "density"), [(0.02, 3, 1.0), (0.02, 3, 4.0), (0.85, 4, 0.25),
                                                          (0.95, 4, 0.25), (0.85, 4, 4.0)])
def test_stipple_keeps_its_tone_at_every_density(tone, spacing, density):
    layer = paper(density=density)
    layer.stipple(flat(tone), spacing=spacing, variation=1.0, color="black")
    a = layer.numpy()
    n = a.shape[0] // 8
    got = 1.0 - a[n:-n, n:-n, 0].mean()
    assert abs(got - tone) < max(0.012, 0.06 * tone), (tone, density, got)


def test_a_steep_taper_keeps_its_wide_end_round():
    layer = dd.Layer(32, 32, background="white")
    layer.ink_lines(np.array([[10, 16, 1], [11, 16, 20]], np.float32), color="black")
    px = layer.numpy()
    assert px[16, 5, 0] < 0.01 and px[16, 8, 0] < 0.01


@pytest.mark.parametrize("style", ["crosshatch", "hatch", "contour", "scribble"])
def test_pen_and_ink_tracks_the_midtones(style):
    for tone in (0.3, 0.5, 0.7):
        layer = paper()
        layer.pen_ink(flat(tone), spacing=6, jitter=0, outline=0, color="black", style=style)
        assert abs(coverage(layer).mean() - tone) < 0.07, (style, tone, float(coverage(layer).mean()))


def test_scribble_is_a_few_long_continuous_lines():
    paths = dd.Layer(192, 192).pen_ink(flat(0.6), style="scribble", spacing=6, outline=0, paths=True)
    assert len(paths) <= 3
    assert sum(len(p) for p in paths) > 2000


def test_banknote_style_is_one_argument_and_explicit_arguments_win():
    photo = _shaded_portrait()
    a = dd.Layer(160, 160, background="white")
    a.engrave(photo, style="banknote")
    b = dd.Layer(160, 160, background="white")
    b.engrave(photo, style="banknote", lines="parallel")
    c = dd.Layer(160, 160, background="white")
    c.engrave(photo)
    assert not np.array_equal(a.numpy(), b.numpy())
    assert not np.array_equal(a.numpy(), c.numpy())


def _shaded_portrait(n=160):
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.hypot(xs - n * 0.5, ys - n * 0.45) / (n * 0.3)
    v = np.where(r < 1, 0.8 - 0.5 * np.clip(1 - r, 0, 1), 0.15).astype(np.float32)
    rgba = np.stack([v, v, v, np.ones_like(v)], -1)
    return dd.Layer.from_numpy(rgba)


def test_certificate_border_has_corner_rosettes_inside_the_rect():
    layer = dd.Layer(400, 300, background="white")
    layer.guilloche(shape="certificate", rect=(10, 10, 380, 280), size=30, count=8, waves=18, width=0.6,
                    color="black")
    ink = 1.0 - layer.numpy()[..., 0]
    assert ink[:8].max() < 0.02 and ink[-8:].max() < 0.02  # nothing outside the rect
    assert ink[:, :8].max() < 0.02 and ink[:, -8:].max() < 0.02
    assert ink[130:170, 150:250].max() < 0.02  # the middle is left for the text
    assert ink[20:100, 20:100].mean() > ink[20:100, 160:240].mean()  # a rosette in the corner
