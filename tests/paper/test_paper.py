import numpy as np
import pytest

import doodla as dd

STOCKS = [c for p in dd.ops() if p["name"] == "paper" for c in p["params"][0]["choices"]]


def sheet(stock="cold_press", w=96, h=64, density=1.0, **kw):
    layer = dd.Layer(w, h, density=density)
    fields = layer.paper(stock, seed=2, **kw)
    return layer, fields


@pytest.mark.parametrize("stock", STOCKS)
def test_each_stock_returns_its_fields(stock):
    layer, fields = sheet(stock)
    assert set(fields) == {"height", "tooth", "absorbency"}
    for f in fields.values():
        assert f.size == layer.size
        lo, hi = f.min_max()
        assert 0.0 <= lo <= hi <= 1.0
    px = layer.numpy()
    assert px[..., 3].mean() > 0.5


def test_papers_differ_and_seed_is_stable():
    a, _ = sheet("kraft")
    b, _ = sheet("kraft")
    c, _ = sheet("cold_press")
    assert np.array_equal(a.numpy(), b.numpy())
    assert np.abs(a.numpy() - c.numpy()).mean() > 0.1


def test_camel_case_and_unknown_stock():
    layer = dd.Layer(32, 32)
    layer.paper(stock="hot_press", lightAngle="45deg")
    with pytest.raises(ValueError, match="Did you mean 'cold_press'"):
        layer.paper("cold_pres")


def test_edge_fold_ruling_age_chain_on_a_sheet():
    layer, _ = sheet("cotton_rag", w=192, h=256)
    out = layer.paper_edge(style="torn", margin=12).fold(pattern="letter").ruling(style="ruled").age(strength=0.6)
    assert out is layer
    px = layer.numpy()
    assert px[2, 2, 3] == 0.0
    assert px[128, 96, 3] > 0.99


def test_holes_and_watermark():
    layer, _ = sheet("laid", w=128, h=96)
    layer.punch(points=[(30, 48)], size=20)
    assert layer.numpy()[48, 30, 3] == 0.0
    mark = np.zeros((96, 128), np.float32)
    mark[30:60, 50:90] = 1
    before = layer.numpy()[45, 70, 1]
    layer.watermark(shape=dd.Field(mark), strength=1.0)
    assert layer.numpy()[45, 70, 1] < before


def test_bad_sides_names_the_problem():
    layer, _ = sheet()
    with pytest.raises(ValueError, match="sides"):
        layer.paper_edge(sides="up")
