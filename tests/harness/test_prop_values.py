"""Props: defaults, required props, copies per render, colors and seeds."""

from pathlib import Path

import numpy as np
import pytest

import doodla as dd


@dd.program(size=(4, 4))
def popper(p, colors: list[str] = ["red", "blue"]):  # noqa: B006 - the point of the test
    p.background(colors.pop(0))


def test_defaults_are_not_shared_between_renders():
    a = dd.render(popper, density=1, facts=False).numpy()[0, 0]
    b = dd.render(popper, density=1, facts=False).numpy()[0, 0]
    np.testing.assert_allclose(a, b)
    assert popper.schema[0]["default"] == ["red", "blue"]


@dd.program(size=(4, 4))
def inverter(p, photo: dd.Image = None):
    p.background(photo.invert())


def test_image_props_are_copied():
    photo = dd.Layer(4, 4, background="black")
    before = photo.numpy().copy()
    out = dd.render(inverter, {"photo": photo}, density=1, facts=False)
    np.testing.assert_allclose(photo.numpy(), before)
    assert out.numpy()[0, 0, 0] > 0.99


@dd.program(size=(4, 4))
def timed(p, t: float = 1.0):
    p.background(255 * t)


def test_program_default_t_wins_unless_t_is_given():
    assert dd.render(timed, density=1, facts=False).numpy()[0, 0, 0] > 0.99
    assert dd.render(timed, {"t": 1.0}, density=1, facts=False).numpy()[0, 0, 0] > 0.99
    assert dd.render(timed, density=1, t=0.0, facts=False).numpy()[0, 0, 0] < 0.01
    img = dd.render(timed, density=1)
    view = img.look(region=(0, 0, 4, 4), density=2, grid=False)
    assert np.asarray(view)[0, 0, 0] > 250


@dd.program(size=(4, 4))
def card(p, text: str):
    p.background(255 if text is None else 0)


def test_missing_required_prop_is_an_error():
    with pytest.raises(TypeError, match="needs the prop 'text'"):
        dd.render(card, density=1)
    assert dd.render(card, {"text": "hi"}, density=1, facts=False).numpy()[0, 0, 0] < 0.01


def test_list_of_image_defaults_are_loaded(tmp_path: Path):
    path = tmp_path / "photo.png"
    dd.Layer(2, 2, background="red").save(str(path))

    @dd.program(size=(4, 4))
    def album(p, photos: list[dd.Image] = [path]):  # noqa: B006
        p.background(photos[0])

    assert dd.render(album, density=1, facts=False).numpy()[1, 1, 0] > 0.99


def test_color_is_one_class():
    seen = {}

    @dd.program(size=(4, 4))
    def colored(p, ink: dd.Color = "#ff8000", gray: dd.Color = 128):
        seen["ink"], seen["gray"], seen["made"] = ink, gray, p.color(1, 2, 3)
        p.background(ink)

    img = dd.render(colored, density=1, facts=False)
    assert type(seen["made"]) is dd.Color
    assert isinstance(seen["ink"], dd.Color) and seen["ink"].hex == "#ff8000"
    assert seen["gray"] == (128, 128, 128, 255)
    np.testing.assert_allclose(img.numpy()[0, 0], [1, 128 / 255, 0, 1], atol=1e-3)
    seen.clear()
    dd.render(colored, {"ink": "0,0,255"}, density=1, facts=False)
    assert seen["ink"] == (0, 0, 255, 255)


@dd.program(size=(4, 4))
def random_layer(p):
    g = p.layer("rand")
    g.background(g.random(255), 255 * g.noise(0.3, 0.5), 0)
    off = p.create_graphics(4, 4)
    off.background(off.random(255))
    p.image(off, 0, 0, 2, 2)


def test_named_and_offscreen_surfaces_follow_the_seed():
    a = dd.render(random_layer, density=1, seed=10, facts=False)
    b = dd.render(random_layer, density=1, seed=20, facts=False)
    assert not np.allclose(a.layers["rand"].numpy()[0, 0], b.layers["rand"].numpy()[0, 0])
    assert not np.allclose(a.numpy()[0, 0], b.numpy()[0, 0])
    c = dd.render(random_layer, density=1, seed=10, facts=False)
    np.testing.assert_array_equal(a.numpy(), c.numpy())


def test_timings_count_ops_that_draw_into_a_layer():
    @dd.program(size=(64, 64))
    def measured(p):
        g = p.layer("ink")
        dd.facts(g)

    img = dd.render(measured, density=1)
    assert "ink" in img.timings["layers_ms"]
