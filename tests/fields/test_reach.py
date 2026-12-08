"""Region renders of programs built from fields ops equal the same crop of a full render,
with each op's declared reach deciding how much margin the region draws."""

import numpy as np
import pytest

import doodla as dd

REGIONS = [(150, 40, 37, 29), (3, 70, 60, 20), (230, 0, 26, 96)]


def _region_matches(prog, region, tol=1e-4):
    full = dd.render(prog, density=1.0, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=1.0, region=region, facts=False)
    x, y, w, h = region
    want = full[y:y + part.height, x:x + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)


def _show(make_field):
    def draw(p):
        p.background(255)
        dd._native.composite(p, make_field().colorize(["#000", "#fff"], space="srgb"))

    return draw


def _lines(make_lines):
    def draw(p):
        p.background(255)
        p.no_fill()
        p.stroke(0)
        p.stroke_weight(1.5)
        for line in make_lines():
            p.begin_shape()
            for x, y in line:
                p.vertex(x, y)
            p.end_shape()

    return draw


def _dots(make_points):
    def draw(p):
        p.background(255)
        p.no_stroke()
        p.fill(0)
        for x, y, r in make_points():
            p.circle(x, y, 2 * r)

    return draw


CASES = {
    # Local: document coordinates and sample-by-sample math.
    "noise": _show(lambda: dd.noise(scale=40, warp=12, style="ridged", seed=4)),
    "cells": _show(lambda: dd.cells(scale=30, seed=4).remap(0, 1, 0.2, 0.9)),
    "ramp_mix": _show(lambda: dd.ramp("radial").mix(dd.pattern("dots", spacing=13), 0.5)),
    "levels": _show(lambda: dd.noise(scale=30, seed=2).levels(black=0.3, white=0.7, gamma=1.4)),
    "tiled": _show(lambda: dd.noise(scale=32, tile=True, seed=5) * dd.cells(scale=40, tile=True, seed=5)),
    "curl_angle": _show(lambda: dd.curl_flow(scale=50, seed=3).angle() * (1 / 6.3) + 0.5),
    # Neighborhoods.
    "blur": _show(lambda: dd.pattern("checkers", spacing=24).blur(radius=5)),
    "sharpen": _show(lambda: dd.noise(scale=20, seed=1).sharpen(radius=3, strength=2)),
    "warp": _show(lambda: dd.pattern("stripes", spacing=10).warp(dd.curl_flow(scale=60, seed=2), distance=14)),
    "slope": _show(lambda: dd.noise(scale=25, seed=6).slope(scale=10)),
    "gradient": _show(lambda: dd.field_gradient(dd.noise(scale=25, seed=6)).magnitude() * 10),
    # Whole-field dependencies fall back to the full canvas and still match.
    "normalize": _show(lambda: dd.noise(scale=40, seed=8).normalize()),
    # Geometry.
    "line_distance": _show(lambda: dd.distance([(10, 10), (200, 80), (250, 5)]).smoothstep(1, 3)),
    "contours": _lines(lambda: [l for lv in dd.noise(scale=50, seed=9).contours([0.3, 0.5, 0.7]) for l in lv["lines"]]),
    "contour_count": _lines(lambda: [l for lv in dd.noise(scale=50, seed=9).contours(6) for l in lv["lines"]]),
    "scatter": _dots(lambda: dd.scatter(spacing=12, seed=3)),
    "pack": _dots(lambda: dd.pack_circles(min_radius=3, max_radius=14, seed=3)),
    "voronoi": _lines(lambda: dd.voronoi(dd.scatter("jitter", spacing=25, seed=2), relax=1)),
    "symmetry": _lines(lambda: dd.place([(0, 0), (9, 3), (4, 8)], dd.symmetry("p31m", cell=30))),
    "streamlines": _lines(lambda: dd.curl_flow(scale=60, seed=1).streamlines(spacing=10, seed=1)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_region_matches_full_render(name):
    prog = dd.program(size=(256, 96))(CASES[name])
    for region in REGIONS:
        _region_matches(prog, region)


def test_raster_distance_matches_through_the_whole_canvas():
    def draw(p):
        p.background(255)
        ink = p.layer("ink")
        ink.no_stroke()
        ink.fill(0)
        ink.circle(40, 48, 50)
        dd._native.composite(p, dd.distance(ink).smoothstep(0, 30).colorize(["#000", "#fff"], space="srgb"))

    prog = dd.program(size=(256, 96))(draw)
    for region in REGIONS:
        _region_matches(prog, region)
