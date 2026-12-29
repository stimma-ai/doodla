"""Tests for raw RGBA byte export (Layer/Image.rgba_bytes) and dd.render_frames."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd


def test_layer_rgba_bytes_matches_numpy_straight_and_premul():
    for w, h in [(1, 1), (3, 2), (7, 5), (17, 9), (65, 13)]:
        c = dd.Canvas(w, h)
        c.no_stroke()
        c.fill(200, 100, 50, 128)
        c.rect(0, 0, w * 0.6, h)
        c.fill(40, 220, 180, 255)
        c.rect(w * 0.6, 0, w * 0.4, h * 0.5)

        for premul in (False, True):
            raw = c.rgba_bytes(premultiplied=premul)
            assert isinstance(raw, bytes)
            assert len(raw) == w * h * 4
            got = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4)

            arr = np.clip(c.numpy(premultiplied=premul), 0.0, 1.0)
            expected = np.floor(arr * 255.0 + 0.5).astype(np.uint8)
            diff = np.abs(got.astype(np.int16) - expected.astype(np.int16))
            assert int(diff.max()) <= 1, f"size=({w},{h}) premul={premul} max_diff={diff.max()}"

        if w >= 3:
            # Straight alpha keeps unpremultiplied RGB (~200, 100, 50); premul scales by ~0.5.
            straight = np.frombuffer(c.rgba_bytes(premultiplied=False), dtype=np.uint8).reshape(h, w, 4)
            premul = np.frombuffer(c.rgba_bytes(premultiplied=True), dtype=np.uint8).reshape(h, w, 4)
            assert straight[0, 0, 0] > 180
            assert 85 <= premul[0, 0, 0] <= 115
            assert straight[0, 0, 3] == premul[0, 0, 3]


def test_rgba_bytes_dither_breaks_banding_and_keeps_mean():
    c = dd.Canvas(256, 8)
    arr = np.zeros((8, 256, 4), dtype=np.float32)
    ramp = 0.4 + np.arange(256, dtype=np.float32) / 256.0 * (4.0 / 255.0)
    arr[:, :, 0] = ramp
    arr[:, :, 1] = ramp
    arr[:, :, 2] = ramp
    arr[:, :, 3] = 1.0
    layer = dd.Layer.from_numpy(arr, premultiplied=True)

    for premul in (False, True):
        plain = np.frombuffer(layer.rgba_bytes(premultiplied=premul, dither=False), dtype=np.uint8).reshape(8, 256, 4)
        dith = np.frombuffer(layer.rgba_bytes(premultiplied=premul, dither=True), dtype=np.uint8).reshape(8, 256, 4)
        runs_plain = int(np.sum(plain[1, 1:, 0] != plain[1, :-1, 0]))
        runs_dith = int(np.sum(dith[1, 1:, 0] != dith[1, :-1, 0]))
        assert runs_dith > 4 * runs_plain
        assert abs(float(dith[:, :, 0].mean()) / 255.0 - float(ramp.mean())) < 0.5 / 255.0


def test_render_frames_matches_render_across_layers_effects_and_rng():
    @dd.program(size=(320, 180))
    def card(p, accent: dd.Color = "#38bdf8", seed: int = 11, t: float = 0.0):
        # Mix canvas drawing, random(), named layers with blend/opacity, and drop_shadow.
        p.no_stroke()
        p.fill(20, 24, 34, 220)
        p.rect(16 + t * 40, 24, 140, 90, 12)
        p.fill(accent)
        p.circle(200 + p.random(-15, 15), 90 + p.noise(t, 0.3) * 20, 28)

        bar = p.layer("bar", blend="normal", opacity=0.9)
        bar.no_stroke()
        bar.fill(accent)
        bar.rect(24, 130, max(4.0, 200.0 * (0.2 + 0.8 * t)), 10, 5)
        bar.drop_shadow(shadow_offset=(2, 3), blur=4, opacity=0.5)

        title = p.layer("title", blend="screen", opacity=0.85)
        title.fill("#ffffff")
        title.text_size(28)
        title.text(f"Frame {t:.2f}", 32, 82)

    times = [0.0, 0.25, 0.5, 0.75, 1.0]
    batch_premul = list(dd.render_frames(card, times, width=320, format="rgba_premul"))
    batch_straight = list(card.render_frames(times, width=320, format="rgba"))
    batch_np_premul = list(dd.render_frames(card, times, width=320, format="numpy_premul"))
    batch_np = list(dd.render_frames(card, times, width=320, format="numpy"))
    batch_imgs = list(dd.render_frames(card, times, width=320, format="image"))

    assert len(batch_premul) == len(times)
    for i, t in enumerate(times):
        ref = dd.render(card, width=320, t=t, facts=False)
        assert batch_premul[i] == ref.rgba_bytes(premultiplied=True)
        assert batch_straight[i] == ref.rgba_bytes(premultiplied=False)
        assert np.array_equal(batch_np_premul[i], ref.numpy(premultiplied=True))
        assert np.array_equal(batch_np[i], ref.numpy(premultiplied=False))
        # Every yielded Image keeps its own pixels even after later frames render.
        assert batch_imgs[i].rgba_bytes(premultiplied=True) == ref.rgba_bytes(premultiplied=True)
        assert set(batch_imgs[i].layers) == {"bar", "title"}

    # only= returns a single named layer on transparency.
    only_frames = list(dd.render_frames(card, times[:2], width=320, only="title", format="rgba_premul"))
    for i, t in enumerate(times[:2]):
        ref_only = dd.render(card, width=320, t=t, only="title", facts=False)
        assert only_frames[i] == ref_only.rgba_bytes(premultiplied=True)


def test_render_frames_isolates_mutable_props_and_validates_args():
    @dd.program(size=(160, 90))
    def mutator(p, items: list[int] = [1, 2], t: float = 0.0):  # noqa: B006
        items.append(99)
        p.fill(255, 255, 255)
        p.rect(10 * len(items), 10, 20 + t * 10, 20)

    caller_items = [1, 2]
    frames = list(dd.render_frames(mutator, [0.0, 0.5, 1.0], props={"items": caller_items}, width=160))
    assert caller_items == [1, 2]
    for i, t in enumerate([0.0, 0.5, 1.0]):
        ref = dd.render(mutator, props={"items": [1, 2]}, width=160, t=t, facts=False)
        assert frames[i] == ref.rgba_bytes(premultiplied=True)

    # Invalid format raises immediately on call before iteration.
    with pytest.raises(ValueError, match="format"):
        dd.render_frames(mutator, [0.0], format="png")

    # Missing layer for only= raises ValueError.
    with pytest.raises(ValueError, match="no layer named"):
        list(dd.render_frames(mutator, [0.0], only="missing"))


def test_render_frames_program_error():
    @dd.program(size=(100, 100))
    def broken(p, t: float = 0.0):
        if t > 0.2:
            raise RuntimeError("boom")
        p.background("black")

    gen = dd.render_frames(broken, [0.0, 0.5], width=100)
    first = next(gen)
    assert len(first) == 100 * 100 * 4
    with pytest.raises(dd.ProgramError, match="boom"):
        next(gen)


def test_render_frames_no_ghosting_across_moving_bounds_and_dither():
    @dd.program(size=(240, 180))
    def mover(p, t: float = 0.0):
        # Move content from top band to bottom band to prove dirty-row clear leaves no ghosts.
        p.no_stroke()
        p.fill(255, 80, 40, 220)
        y = 10.0 + t * 130.0
        p.rect(20.0 + t * 60.0, y, 80.0, 24.0, 6.0)
        p.drop_shadow(shadow_offset=(3, 4), blur=5, opacity=0.6)

    times = [0.0, 0.5, 1.0, 0.0]
    for fmt in ("rgba_premul", "rgba"):
        for dither in (False, True):
            frames = list(dd.render_frames(mover, times, width=240, format=fmt, dither=dither))
            for i, t in enumerate(times):
                ref = dd.render(mover, width=240, t=t, facts=False).rgba_bytes(
                    premultiplied=(fmt == "rgba_premul"), dither=dither
                )
                assert frames[i] == ref, f"mismatch at frame {i} fmt={fmt} dither={dither}"


def test_video_bench_programs_render_cleanly():
    from doodla._video_bench import PROGRAMS

    for name, prog in PROGRAMS.items():
        frames = list(dd.render_frames(prog, [0.0, 0.5], width=320, format="rgba_premul"))
        assert len(frames) == 2
        w, h = 320, 180
        assert len(frames[1]) == w * h * 4
        arr = np.frombuffer(frames[1], dtype=np.uint8).reshape(h, w, 4)
        assert int(arr[:, :, 3].max()) > 0, f"{name} drew nothing at t=0.5"
