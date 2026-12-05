"""A region render has exactly the pixels of the same area of a full render."""

import numpy as np
import pytest

import doodla as dd


def _region_matches(prog, region, density=1.0, tol=1e-5, **kw):
    full = dd.render(prog, density=density, facts=False, **kw).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False, **kw)
    x, y, w, h = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


@dd.program(size=(256, 16))
def far_blur(p):
    p.no_stroke()
    p.fill(255)
    p.rect(20, 0, 60, 16)
    p.blur(48, edges="extend")


def test_blur_from_far_outside_the_region():
    part = _region_matches(far_blur, (150, 0, 4, 4))
    assert part.numpy()[0, 0, 3] > 0.05


@dd.program(size=(256, 16))
def image_background(p):
    p.background(dd.Layer.from_numpy(np.array([[0, 255]], dtype=np.uint8)))


def test_image_background_spans_the_document_not_the_region():
    _region_matches(image_background, (180, 0, 4, 4), tol=1e-4)
    _region_matches(image_background, (3, 2, 40, 9), density=2.0, tol=1e-4)


@dd.program(size=(50, 100))
def solid(p):
    p.background(255, 0, 0)


def test_whole_document_region_rounds_like_the_full_render():
    full = dd.render(solid, density=0.05, facts=False)
    part = dd.render(solid, density=0.05, region=(0, 0, 50, 100), facts=False)
    assert part.size == full.size == (3, 5)


@dd.program(size=(200, 60))
def named_layer_drawn_back(p):
    g = p.layer("ink")
    g.fill(255, 0, 0)
    g.circle(30, 30, 40)
    p.background(255)
    p.image(g, 100, 0)


def test_drawing_a_named_layer_onto_the_canvas():
    _region_matches(named_layer_drawn_back, (120, 10, 20, 20), tol=1e-4)


@dd.program(size=(200, 60))
def reads_pixels(p):
    p.background(255)
    p.fill(0)
    p.rect(0, 0, 50, 60)
    snap = p.get()
    p.image(snap, 120, 0)


def test_programs_that_read_pixels_back():
    _region_matches(reads_pixels, (130, 10, 20, 20), tol=1e-4)


def test_a_declared_reach_widens_the_margin_without_rendering_everything():
    @dd.program(size=(2000, 40))
    def wide(p):
        # Stands in for an op that declares it reads 300 units around each pixel.
        p._state["reach"].append(300.0)
        p.background(200)

    img = dd.render(wide, density=1, region=(1000, 10, 10, 10))
    assert img.timings.get("region_passes") == 2
    assert img.size == (10, 10)


def test_region_must_be_finite_and_inside():
    with pytest.raises(ValueError, match="outside"):
        dd.render(solid, density=1, region=(500, 500, 4, 4))
    with pytest.raises(ValueError, match="finite"):
        dd.render(solid, density=1, region=(0, 0, float("nan"), 4))


@dd.program(size=(40, 30))
def grows(p):
    p.background(255)
    g = p.layer("framed")
    g.fill(0)
    g.rect(5, 5, 10, 10)
    # Stands in for an op that grows its layer: a 6-unit red border all around.
    big = dd.Layer(52, 42, density=g.density, background="red")
    dd._native.set_origin(big, -6, -6)
    p._state["layers"]["framed"] = (big, "normal", 1.0)


def test_render_is_the_document_unless_expanded():
    img = dd.render(grows, density=2, facts=False)
    assert img.size == (80, 60) and img.origin == (0, 0)
    assert img.layers["framed"].size == (80, 60)
    wide = dd.render(grows, density=2, expand=True)
    assert wide.size == (104, 84)
    assert wide.origin == pytest.approx((-6, -6))
    assert wide.facts["canvas"]["origin"] == [-6, -6]
    px = wide.numpy()
    assert px[0, 0, 0] > 0.99 and px[0, 0, 1] < 0.01
    # The document part of the expanded render is the plain render.
    np.testing.assert_allclose(px[12:72, 12:92], img.numpy(), atol=1e-6)
    with pytest.raises(ValueError, match="expand"):
        dd.render(grows, density=2, expand=True, region=(0, 0, 4, 4))


@dd.program(size=(40, 30))
def moved_layer(p):
    p.background(255)
    g = p.layer("ink")
    g.fill(0, 0, 255)
    g.rect(0, 0, 40, 30)
    dd._native.set_origin(g, 10, 5)


def test_named_layers_are_placed_by_document_position():
    img = dd.render(moved_layer, density=1, facts=False).numpy()
    assert img[2, 2, 2] > 0.99 and img[2, 2, 0] > 0.99  # white, above and left of the layer
    assert img[10, 20, 0] < 0.01 and img[10, 20, 2] > 0.99  # blue
    _region_matches(moved_layer, (5, 2, 20, 10))
