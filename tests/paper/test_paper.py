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
