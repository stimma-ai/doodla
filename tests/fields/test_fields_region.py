"""Field generators sample at document positions, so a region of the canvas
matches the same area of the whole."""

import numpy as np
import pytest

import doodla as dd

def _crop(f, x, y, w, h):
    return f.numpy()[y * 2:(y + h) * 2, x * 2:(x + w) * 2]


def _at(op, region, **kw):
    # A field op filling a grid whose origin is not (0, 0): call through the native
    # dispatcher with an explicit extent, as the render layer does for regions.
    from doodla import _native

    x, y, w, h = region
    layer = dd.Layer.from_numpy(np.zeros((h * 2, w * 2, 4), np.float32), density=2)
    _native.set_origin(layer, x, y)
    return getattr(dd, op)(like=layer, **kw)


@pytest.mark.parametrize("op,kw", [
    ("noise", {"scale": 40, "seed": 3}),
    ("noise", {"scale": 40, "warp": 20, "style": "ridged", "seed": 3}),
    ("cells", {"scale": 30, "seed": 3}),
    ("pattern", {"kind": "dots", "spacing": 13, "center": (0, 0)}),
    ("ramp", {"kind": "radial", "center": (100, 75), "radius": 90}),
    ("distance", {"source": [(20, 20), (180, 130)]}),
])
def test_region_matches_whole(op, kw):
    full = _at(op, (0, 0, 200, 150), **kw)
    part = _at(op, (70, 40, 50, 30), **kw)
    assert np.allclose(part.numpy(), _crop(full, 70, 40, 50, 30), atol=1e-4)


def test_curl_flow_region_matches_whole():
    full = _at("curl_flow", (0, 0, 200, 150), scale=60, seed=2)
    part = _at("curl_flow", (70, 40, 50, 30), scale=60, seed=2)
    fx = full.fields()[0]
    px = part.fields()[0]
    # Gradients at the region's own border are one-sided; compare the interior.
    assert np.allclose(px.numpy()[2:-2, 2:-2], _crop(fx, 70, 40, 50, 30)[2:-2, 2:-2], atol=1e-3)


def _in_canvas(op, region, canvas=(0, 0, 200, 150), **kw):
    """A field op filling `region` of a larger document canvas, as a region render calls it."""
    from doodla import _native

    x, y, w, h = region
    layer = dd.Layer.from_numpy(np.zeros((h, w, 4), np.float32))
    _native.set_origin(layer, x, y)
    return getattr(dd, op)(like=layer, _canvas=canvas, **kw)


@pytest.mark.parametrize("op,kw", [
    ("ramp", {}),
    ("ramp", {"kind": "linear", "angle": 0.5}),
    ("pattern", {"kind": "dots", "spacing": 13}),
    ("pattern", {"kind": "stripes", "spacing": 9, "angle": 0.3}),
    ("noise", {"scale": 40, "seed": 3, "tile": True}),
    ("noise", {"scale": 40, "seed": 3, "tile": True, "kind": "simplex", "z": 0.3}),
    ("cells", {"scale": 30, "seed": 3, "tile": True}),
])
def test_defaults_and_tiling_follow_the_document_canvas(op, kw):
    full = _in_canvas(op, (0, 0, 200, 150), **kw)
    part = _in_canvas(op, (70, 40, 50, 30), **kw)
    assert np.allclose(part.numpy(), full.numpy()[40:70, 70:120], atol=1e-4)


@pytest.mark.parametrize("tile", [False, True])
def test_curl_flow_region_matches_whole_to_its_edges(tile):
    full = _in_canvas("curl_flow", (0, 0, 200, 150), scale=60, seed=2, tile=tile)
    part = _in_canvas("curl_flow", (70, 40, 50, 30), scale=60, seed=2, tile=tile)
    for p, f in zip(part.fields(), full.fields()):
        assert np.allclose(p.numpy(), f.numpy()[40:70, 70:120], atol=1e-3)


def test_tiled_flows_and_simplex_noise_are_seamless():
    flow = dd.curl_flow(extent=(100, 80), density=2, scale=20, seed=3, tile=True)
    assert all(c.seam_error() < 1.5 for c in flow.fields())
    for z in (None, 0.0, 0.37):
        kw = {} if z is None else {"z": z}
        f = dd.noise(kind="simplex", tile=True, scale=20, seed=3, extent=(100, 80), density=2, **kw)
        assert f.seam_error() < 1.5
