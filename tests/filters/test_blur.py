import inspect

import numpy as np
import pytest

import doodla as dd


def edge_layer():
    """Black left half, white right half, opaque, 64 x 64 at density 1."""
    a = np.zeros((64, 64, 4), np.float32)
    a[..., 3] = 1.0
    a[:, 32:, :3] = 1.0
    return dd.Layer.from_numpy(a)


def test_blur_with_mask_changes_only_the_masked_half():
    layer = edge_layer()
    mask = np.zeros((64, 64), np.float32)
    mask[:32] = 1.0
    out = layer.blur(radius=3, mask=dd.Field(mask), edges="extend")
    assert out is layer
    px = layer.numpy()
    # Top half: the edge is soft, and brighter than 0.5 at the boundary (linear light).
    assert 0.5 < px[10, 31, 0] < 0.8
    assert 0.75 < px[10, 32, 0] < 0.95
    # Bottom half: untouched.
    assert px[50, 31, 0] == 0.0 and px[50, 32, 0] == 1.0
    assert np.allclose(px[..., 3], 1.0)


def test_blur_amount_and_encoded_mode():
    a, b = edge_layer(), edge_layer()
    a.blur(3, linear=False, edges="extend")
    b.blur(3, linear=False, edges="extend", amount=0.5)
    pa, pb = a.numpy(), b.numpy()
    assert abs(pa[5, 31, 0] + pa[5, 32, 0] - 1.0) < 1e-4
    assert abs(pb[5, 31, 0] - pa[5, 31, 0] / 2) < 1e-5


def test_radius_accepts_units_and_fields():
    layer = dd.Layer(64, 64, density=2, background="white")
    assert layer.size == (128, 128) and layer.density == 2
    layer.blur(radius="2px")
    radii = dd.Field(np.linspace(0, 8, 64 * 64, dtype=np.float32).reshape(64, 64))
    layer.blur(radius=radii)


def test_errors_name_the_op_and_parameter():
    layer = edge_layer()
    with pytest.raises(TypeError, match=r"unexpected argument 'raduis'.*Did you mean 'radius'"):
        layer.blur(raduis=2)
    with pytest.raises(ValueError, match=r"blur: radius must be between"):
        layer.blur(radius=-1)
    with pytest.raises(ValueError, match=r"blur: edges must be one of.*Did you mean 'extend'"):
        layer.blur(edges="extnd")
    with pytest.raises(TypeError, match=r"blur: linear expects True or False"):
        layer.blur(linear="yes")


def test_generated_surface():
    sig = inspect.signature(dd.Layer.blur)
    assert list(sig.parameters)[:4] == ["self", "radius", "linear", "edges"]
    assert sig.parameters["mask"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "Gaussian blur" in dd.Layer.blur.__doc__
    names = {s["name"] for s in dd.ops()}
    assert {"blur", "noise"} <= names
    c = dd.Canvas(10, 5, density=3)
    assert isinstance(c, dd.Layer) and c.size == (30, 15)
    assert c.blur(1) is c


def test_help_prints(capsys):
    dd.help("blur")
    out = capsys.readouterr().out
    assert "radius" in out and "mask" in out
    with pytest.raises(ValueError, match="Did you mean 'blur'"):
        dd.help("blurr")


def test_save_round_trip(tmp_path):
    from PIL import Image

    layer = edge_layer()
    path = tmp_path / "edge.png"
    layer.save(path)
    img = np.asarray(Image.open(path))
    assert img.shape == (64, 64, 4)
    assert img[0, 0, 0] == 0 and img[0, 40, 0] == 255
    back = dd.load_image(str(path))
    assert np.allclose(back.numpy(), layer.numpy(), atol=1 / 255)
