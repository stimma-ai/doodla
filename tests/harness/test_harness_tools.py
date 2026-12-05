"""Facts, look, bench, sweep sheets, docs and the golden helper."""

import numpy as np
import pytest

import doodla as dd
from doodla import bench, docs, sheets


def test_golden_rejects_nan(tmp_path, monkeypatch):
    import conftest

    monkeypatch.setattr(conftest, "GOLDEN_DIR", tmp_path)
    layer = dd.Layer(4, 4, background="gray")
    monkeypatch.setenv("DOODLA_BLESS", "1")
    conftest.assert_golden(layer, "nan_check")
    monkeypatch.delenv("DOODLA_BLESS")
    px = layer.numpy()
    px[1, 2, 0] = np.nan
    with pytest.raises(pytest.fail.Exception, match="not finite"):
        conftest.assert_golden(px, "nan_check")


def test_a_single_ink_pixel_is_not_empty():
    @dd.program(size=(128, 128))
    def dot(p):
        g = p.layer("dot")
        g.no_stroke()
        g.fill(255, 0, 0)
        g.rect(64, 64, 1, 1)
        solid = p.layer("solid")
        solid.background(255, 0, 0)

    img = dd.render(dot, density=1)
    assert not img.facts["layers"]["dot"]["empty"]
    assert not img.facts["layers"]["solid"]["empty"]
    assert img.facts["layers"]["solid"]["ink_box"] is not None
    assert not any("drew nothing" in w for w in img.warnings)


def test_look_outside_the_image_is_an_error():
    with pytest.raises(ValueError, match="outside"):
        dd.look(dd.Layer(20, 20), region=(-100, -100, 4, 4), grid=False)


def test_bench_times_object_methods():
    out = bench.run_family("fields", sizes=(16,), ops=["flow.rotate"])
    assert "flow.rotate" in out["ops"], out
    with pytest.raises(ValueError, match="no op or program"):
        bench.run_family("fields", sizes=(16,), ops=["flow.rotaet"])


def test_sweep_shows_every_choice(monkeypatch):
    if not sheets._has("pattern"):
        pytest.skip("no pattern op")
    seen = []
    real = sheets.run_op

    def spy(op, base, args=None, *a, **k):
        seen.append(dict(args or {}))
        return real(op, base, args, *a, **k)

    monkeypatch.setattr(sheets, "run_op", spy)
    sheets.sweep("pattern", steps=3, px=32)
    spec = sheets.spec("pattern")
    for p in spec["params"]:
        if p["choices"]:
            assert set(p["choices"]) <= {a.get(p["name"]) for a in seen}, p["name"]


def test_docs_are_deterministic_and_clean(tmp_path):
    docs.write(tmp_path)
    first = {p.name: p.read_text() for p in tmp_path.glob("*.md")}
    docs.write(tmp_path)
    second = {p.name: p.read_text() for p in tmp_path.glob("*.md")}
    assert first == second
    p5 = first["p5.md"]
    assert "str(object" not in p5
    assert "## Constants" in p5
    assert "| `noFill" not in p5
