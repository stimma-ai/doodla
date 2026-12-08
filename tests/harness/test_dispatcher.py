"""Tests for the generic Python/Rust op dispatcher: NaN/Inf rejection, _canvas, mask/amount."""

import math

import numpy as np
import pytest

import doodla as dd
from doodla import _native, _ops


def _layer(w=32, h=32, value=0.5):
    arr = np.full((h, w, 4), value, dtype=np.float32)
    arr[..., 3] = 1.0
    return dd.Layer.from_numpy(arr)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_dispatcher_rejects_non_finite_numeric_args(bad):
    layer = _layer()
    with pytest.raises(ValueError, match="blur.*radius"):
        layer.blur(bad)
    with pytest.raises(ValueError, match="blur.*amount"):
        layer.blur(1.0, amount=bad)
    with pytest.raises(ValueError, match="noise.*scale"):
        dd.noise(scale=bad, extent=(32, 32))
    with pytest.raises(ValueError, match="noise.*extent"):
        dd.noise(scale=10, extent=(bad, 32))
    with pytest.raises(ValueError, match="noise.*_density"):
        dd.noise(scale=10, extent=(32, 32), density=bad)
    with pytest.raises(ValueError, match="blur.*_canvas"):
        _native.call_op("blur", layer, radius=1.0, _canvas=(0.0, 0.0, bad, 32.0))


def test_canvas_validation_and_region_propagation():
    layer = _layer()
    # Accepts both (x, y, w, h) and (w, h)
    _native.call_op("blur", layer, radius=0.0, _canvas=(0.0, 0.0, 400.0, 300.0))
    _native.call_op("blur", layer, radius=0.0, _canvas=(400.0, 300.0))
    with pytest.raises(ValueError, match="blur.*_canvas"):
        _native.call_op("blur", layer, radius=0.0, _canvas=(0.0, 0.0, -10.0, 30.0))
    with pytest.raises(TypeError, match="blur.*_canvas"):
        _native.call_op("blur", layer, radius=0.0, _canvas="bad")

    seen = {}

    @dd.program(size=(400, 300))
    def prog(p):
        seen["env_canvas"] = _ops.ENV.get().get("_canvas")
        seen.setdefault("extents", []).append(p.extent)
        p.blur(0)

    dd.render(prog, density=1, region=(150, 100, 60, 40))
    assert seen["env_canvas"] == pytest.approx((0.0, 0.0, 400.0, 300.0))
    # The first pass draws only the region and its margin (blur declares no reach yet,
    # so a second pass renders the whole document).
    first = seen["extents"][0]
    assert first[2] < 400.0 and first[3] < 300.0


def test_mask_and_amount_combinations():
    arr = np.zeros((16, 16, 4), dtype=np.float32)
    arr[..., 3] = 1.0
    arr[:, 8:, :3] = 1.0

    # amount=0 leaves layer unchanged
    l0 = dd.Layer.from_numpy(arr)
    l0.blur(4, amount=0.0)
    assert np.array_equal(l0.numpy(), arr)

    # amount=1 matches unmasked blur
    l1 = dd.Layer.from_numpy(arr)
    l1.blur(4, amount=1.0)
    l_ref = dd.Layer.from_numpy(arr)
    l_ref.blur(4)
    assert np.allclose(l1.numpy(), l_ref.numpy(), atol=1e-6)

    # Field mask + amount=0.5 mixes linearly with original
    mask_arr = np.zeros((16, 16), dtype=np.float32)
    mask_arr[:8, :] = 1.0
    mask = dd.Field(mask_arr, extent=l_ref.extent)
    lm = dd.Layer.from_numpy(arr)
    lm.blur(4, mask=mask, amount=0.5)
    got = lm.numpy()
    expected = arr.copy()
    expected[:8] = 0.5 * arr[:8] + 0.5 * l_ref.numpy()[:8]
    assert np.allclose(got, expected, atol=1e-5)

    # Layer mask uses its alpha channel
    mask_rgba = np.zeros((16, 16, 4), dtype=np.float32)
    mask_rgba[:8, :, 3] = 1.0
    ml = dd.Layer.from_numpy(mask_rgba)
    ll = dd.Layer.from_numpy(arr)
    ll.blur(4, mask=ml, amount=0.5)
    assert np.allclose(ll.numpy(), expected, atol=1e-5)


def test_duplicate_positional_and_keyword_arg_rejected():
    layer = _layer()
    with pytest.raises(TypeError, match="multiple values"):
        layer.blur(2.0, radius=3.0)
    with pytest.raises(TypeError, match="at most"):
        layer.blur(1, 2, 3, 4, 5, 6, 7)
