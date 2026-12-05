"""A certificate border says where its corner rosettes are."""

from __future__ import annotations

import numpy as np

import doodla as dd


def test_certificate_returns_its_rosettes():
    layer = dd.Layer(600, 400, density=1, background=255)
    info = layer.guilloche(shape="certificate", size=40, _inch=100)
    assert set(info) == {"rosettes", "rect", "strip"}
    rs = info["rosettes"]
    assert len(rs) == 4
    x, y, w, h = info["rect"]
    tl, tr, bl, br = rs
    assert tl["x"] < tr["x"] and tl["y"] < bl["y"]
    for r in rs:
        assert x < r["x"] < x + w and y < r["y"] < y + h
        assert 0 < r["inner"] < r["radius"]
        # Ink around the ring, and the reported center is the ring's center.
        a = 1 - layer.numpy()[..., :3].mean(-1)
        ring = a[int(r["y"]) - 2:int(r["y"]) + 3, int(r["x"] + 0.5 * (r["inner"] + r["radius"])) - 2:
                 int(r["x"] + 0.5 * (r["inner"] + r["radius"])) + 3]
        assert ring.max() > 0.2


def test_other_shapes_return_the_layer():
    layer = dd.Layer(200, 200, density=1)
    assert layer.guilloche(center=(100, 100), radius=60) is layer
