"""Regression tests for color ops, lookup tables and dust."""

import numpy as np
import pytest

import doodla as dd


def layer(a):
    return dd.Layer.from_numpy(np.ascontiguousarray(a, np.float32), premultiplied=True)


def gray(v=0.5, n=4):
    a = np.full((n, n, 4), v, np.float32)
    a[..., 3] = 1
    return a


def test_temperature_keeps_each_colors_brightness():
    a = np.array([[[1, 0, 0, 1], [0.2, 0.6, 0.9, 1]]], np.float32)
    x = layer(a)
    x.temperature(warmth=1)
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = lambda c: lin(c[..., :3]) @ np.array([0.2126, 0.7152, 0.0722])
    assert np.allclose(y(x.numpy()[0]), y(a[0]), rtol=2e-3)


def test_match_color_sees_a_thin_reference():
    r = np.zeros((1000, 1000, 4), np.float32)
    r[:, 1] = [1, 0, 0, 1]
    x = layer(gray())
    x.match_color(reference=layer(r))
    assert x.numpy()[0, 0, 0] > 0.9


def test_match_color_takes_the_palette_dict():
    photo = layer(np.random.default_rng(1).random((32, 32, 4), dtype=np.float32) * [1, 1, 1, 0] + [0, 0, 0, 1])
    pal = dd.palette(photo, n=3)
    x = layer(gray())
    x.match_color(palette=pal)
    y = layer(gray())
    y.match_color(palette=pal["colors"])
    assert np.isfinite(x.numpy()).all() and np.isfinite(y.numpy()).all()


@pytest.mark.parametrize("text", ["LUT_3D_SIZE 4294967296\n", "LUT_1D_SIZE 2\n0 0 0\n-inf 1 1\n"])
def test_bad_tables_are_errors(text):
    with pytest.raises(ValueError):
        layer(gray()).lut(text)


def test_shaper_and_cube_in_one_file():
    t = "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n1 1 1\n"
    for b in range(2):
        for g in range(2):
            for r in range(2):
                t += f"{1 - r} {1 - g} {1 - b}\n"
    x = layer(gray(0.25))
    x.lut(t)
    assert abs(x.numpy()[0, 0, 0] - 0.75) < 1e-4


def test_lut_path_with_a_keyword_in_its_name(tmp_path):
    p = tmp_path / "LUT_3D_SIZE-neutral.cube"
    p.write_text("LUT_1D_SIZE 2\n0 0 0\n0.5 0.5 0.5\n")
    x = layer(gray(1.0))
    x.lut(str(p))
    assert abs(x.numpy()[0, 0, 0] - 0.5) < 1e-5


@pytest.mark.parametrize("look", ["warm_film", "cool", "faded", "bleach_bypass", "cross_process", "teal_orange"])
def test_named_looks_change_the_picture(look):
    a = np.random.default_rng(2).random((16, 16, 4), dtype=np.float32)
    a[..., 3] = 1
    x = layer(a)
    x.lut(look=look)
    d = np.abs(x.numpy() - a)
    assert 0.01 < d.mean() < 0.25


def test_lut_needs_a_table_or_a_look_and_none_passes_through():
    a = gray(0.3)
    x = layer(a)
    with pytest.raises(TypeError, match="needs cube= .* or look="):
        x.lut()
    x.lut(look="none")
    assert np.allclose(x.numpy(premultiplied=True), a)


def test_zero_size_dust_leaves_no_mark():
    x = layer(gray(0.0, 100))
    x.dust(size=0, scratches=0, seed=1)
    assert x.numpy()[..., 0].max() == 0



@pytest.mark.parametrize(
    "op,name,lo,hi,extra",
    [
        ("exposure", "stops", -1.0, 1.5, {}),
        ("add_noise", "strength", 0.0, 0.2, {"seed": 2}),
        ("sharpen", "strength", 0.5, 3.0, {"radius": 2}),
    ],
)
def test_field_controls_match_the_number_on_each_side(op, name, lo, hi, extra):
    a = np.random.default_rng(5).random((24, 32, 4), dtype=np.float32)
    a[..., 3] = 1
    f = np.full((24, 32), lo, np.float32)
    f[:, 16:] = hi
    x = layer(a)
    getattr(x, op)(**{name: dd.Field(f)}, **extra)
    for v, cols in ((lo, slice(0, 16)), (hi, slice(16, 32))):
        y = layer(a)
        getattr(y, op)(**{name: v}, **extra)
        assert np.allclose(x.numpy()[4:20, cols][:, 3:-3], y.numpy()[4:20, cols][:, 3:-3], atol=1e-3), (op, v)
