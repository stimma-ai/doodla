import numpy as np

import doodla as dd
from doodla import inputs, sheets


def test_standard_inputs():
    s = inputs.scene(128)
    assert s.size == (128, 128) and s.extent[2] == inputs.DOC
    assert np.allclose(s.numpy()[..., 3], 1)
    sh = inputs.shapes(128).numpy()
    assert sh[..., 3].min() == 0 and sh[..., 3].max() > 0.99
    assert inputs.gradients(64).size == (64, 64)
    for name in inputs.photos():
        assert inputs.photo(name, 64).size == (64, 64)


def test_grid_composes_labeled_cells():
    cells = [inputs.scene(64), inputs.shapes(64), dd.noise(scale=20, extent=(64, 64)), None]
    pic = sheets.grid(cells, ["a", "b", "c", ""], cols=2, cell=64, title="t")
    assert pic.width > 128 and pic.height > 128


def test_sweep_any_op():
    pic = sheets.sweep("blur", steps=3, px=48)
    assert pic.width > 3 * 48


def test_look_and_compare(tmp_path):
    a = dd.Layer.from_numpy(np.ones((40, 60, 4), np.float32) * 0.5)
    b = a.copy().blur(3)
    view = dd.look(a, grid=True, path=tmp_path / "look.png")
    assert (tmp_path / "look.png").is_file() and view.width > 60
    crop = dd.look(a, region=(10, 10, 20, 10), grid=False)
    assert crop.width >= 20
    cmp = dd.compare(a, b)
    assert cmp.width > 3 * 60


def test_nice_step():
    from doodla.look import nice_step

    assert nice_step(1000) == 100
    assert nice_step(504) == 100
    assert nice_step(7.2) == 1


def test_cli_render_props_and_look(tmp_path, capsys):
    from doodla.cli import main

    src = tmp_path / "prog.py"
    src.write_text("import doodla as dd\n\n@dd.program(size=(200, 100))\ndef main(p, k: float = 1.0):\n    p.blur(k)\n")
    out = tmp_path / "o.png"
    assert main(["render", str(src), "-p", "k=2", "--width", "64", "-o", str(out), "--facts",
                 str(tmp_path / "f.json")]) == 0
    assert out.is_file() and (tmp_path / "f.json").is_file()
    assert main(["props", str(src)]) == 0
    assert '"k"' in capsys.readouterr().out
    assert main(["look", str(out), "-o", str(tmp_path / "l.png")]) == 0
    assert main(["render", str(src), "-p", "q=1"]) == 1


def test_docs_and_gallery(tmp_path):
    from doodla import docs, gallery

    pages = docs.write(tmp_path / "api")
    assert any(p.name == "filters.md" for p in pages)
    assert "### `blur`" in (tmp_path / "api" / "filters.md").read_text()
    page = gallery.write(tmp_path / "g" / "index.html")
    assert page.read_text().startswith("<!doctype html>")


def test_standard_arguments_by_name():
    base = inputs.paper(64)
    assert base.numpy()[0, 0, 3] == 1
    pts = sheets._standard_value({"name": "points", "kind": "any"}, base, "material")
    assert pts.shape == (64, 2) and pts[:, 0].min() > 0 and pts[:, 0].max() < 1000
    sites = sheets._standard_value({"name": "points", "kind": "any"}, base, "field")
    assert sites.shape == (40, 2)
    blob = sheets._standard_value({"name": "shape", "kind": "any"}, base)
    assert blob.shape == (48, 2)
    corners = sheets._standard_value({"name": "corners", "kind": "points"}, base)
    assert len(corners) == 4


def test_showcase_runs_script_style_modules(tmp_path, monkeypatch):
    mod = tmp_path / "demo.py"
    mod.write_text(
        "from pathlib import Path\nimport doodla.sheets as s\n"
        "def sheet(cells, cols, title):\n    raise AssertionError('helper, not the showcase')\n"
        "def main(argv):\n    s.OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "    s.save(s.inputs.scene(32), s.OUT_DIR / 'demo-part.png')\n"
    )
    monkeypatch.setattr(sheets, "SHEETS_DIR", tmp_path)
    monkeypatch.setattr(sheets, "OUT_DIR", tmp_path / "out")
    written = sheets.showcase("demo")
    assert [p.name for p in written] == ["demo-part.png"]


def test_sweep_range_narrows_bare_safety_limits():
    p = {"sweep": None, "range": (0.0, 1e5), "default": 4.0, "kind": "float"}
    assert sheets.sweep_range(p) == (0.0, 12.0)
    assert sheets.sweep_range({**p, "sweep": (1.0, 2.0)}) == (1.0, 2.0)
    assert sheets.sweep_range({**p, "range": (0.0, 1.0), "default": 0.5}) == (0.0, 1.0)
    assert sheets.sweep_range({"sweep": None, "range": None, "default": None, "kind": "float"}) is None
    assert sheets.sweep_range({"sweep": None, "range": (0.0, 1e5), "default": None, "kind": "length"}) == (0.0, 20.0)
