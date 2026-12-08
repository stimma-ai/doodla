"""The API reference tells the truth: its examples run, the generated pages match the
registry, signatures are unambiguous, and errors list the valid choices."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import doodla as dd
from doodla import _ops, docs

REPO = Path(__file__).resolve().parents[2]
PHOTO = REPO / "assets" / "test" / "pearl-earring.jpg"

EXAMPLES = [(s["name"], code) for s in sorted(_ops.ops(), key=lambda s: s["name"]) for code in docs.examples(s)]


def test_ops_have_examples_to_check():
    assert len(EXAMPLES) > 40


@pytest.mark.parametrize("op,code", EXAMPLES, ids=[f"{n}:{i}" for i, (n, _) in enumerate(EXAMPLES)])
def test_op_doc_example_runs(op, code):
    photo = dd.load_image(PHOTO, density=0.25)

    @dd.program(size=(1000, 1000))
    def run(p):
        names = {"dd": dd, "np": np, "p": p, "layer": p, "photo": photo, "t": 0.5, "frame": 3}
        exec(compile(code, f"<{op} example>", "exec"), names)  # noqa: S102 - the doc's own example

    dd.render(run, width=160, facts=False)


def test_generated_docs_match_the_registry():
    stale = [name for name, text in docs.pages().items()
             if not (docs.DOCS / name).is_file() or (docs.DOCS / name).read_text() != text]
    assert not stale, f"docs/api is out of date for {stale}; run ./dev docs"


def test_field_signature_has_one_font_size():
    import inspect

    params = list(inspect.signature(dd.text_field).parameters)
    assert params.count("font_size") == 1 and "size" not in params
    assert "extent" in params and "like" in params and "density" in params
    md = docs.op_markdown(next(s for s in _ops.ops() if s["name"] == "text_field"))
    assert md.count("extent=") == 1


def test_grid_keywords_work_and_old_spellings_name_the_new_one():
    f = dd.text_field("A", 10, 40, font_size=30, extent=(64, 48), density=2)
    assert (f.width, f.height) == (128, 96)
    n = dd.noise(extent=(32, 16))
    assert (n.width, n.height) == (32, 16)
    n = dd.noise(extent=(8, 4, 32, 16))
    assert tuple(n.extent) == (8, 4, 32, 16)
    for old, new in (("size", "extent"), ("grid_size", "extent"), ("grid_density", "density")):
        with pytest.raises(TypeError, match=f"'{old}': it is called '{new}' now"):
            dd.noise(**{old: (32, 16) if new == "extent" else 2})


def test_text_paths_returns_what_its_doc_says():
    r = dd.text_paths("Hi", 10, 40, font_size=30)
    assert set(r) >= {"outlines", "glyphs", "bounds", "font_size"}
    assert {"text", "x", "y", "contours"} <= set(r["glyphs"][0])
    spec = next(s for s in _ops.ops() if s["name"] == "text_paths")
    assert "'glyphs'" in spec["doc"]


def test_text_layout_doc_names_its_keys():
    r = dd.text_layout("Hello", font_size=20)
    spec = next(s for s in _ops.ops() if s["name"] == "text_layout")
    for key in r:
        assert f"'{key}'" in spec["doc"], key


@pytest.mark.parametrize("leading", ["0.85em", "85%"])
def test_relative_leading_works_with_fit(leading):
    r = dd.text_layout("ONE\nTWO", 0, 0, width=300, fit="width", leading=leading)
    assert r["leading"] == pytest.approx(0.85 * r["font_size"], rel=1e-3)
    assert r["lines"][1]["baseline"] - r["lines"][0]["baseline"] == pytest.approx(0.85 * r["font_size"], rel=1e-3)


def test_absolute_leading_still_works():
    r = dd.text_layout("a\nb", font_size=20, leading=30)
    assert r["leading"] == pytest.approx(30)
    r = dd.text_layout("a\nb", font_size=20, leading="5mm", _inch=72)
    assert r["leading"] == pytest.approx(72 * 5 / 25.4)


def test_enum_errors_list_the_choices():
    with pytest.raises(ValueError, match="cotton_rag"):
        dd.Layer(32, 32).paper(stock="cottonrag")


def test_ink_name_errors_list_the_inks():
    art = dd.Layer(32, 32, background="black")
    with pytest.raises(ValueError, match=r"Inks: black, blue.*pink"):
        dd.Layer(32, 32, background="white").riso(art, ink="neon_pink")
    dd.Layer(32, 32, background="white").riso(art, ink="fluorescent_pink")


def test_readme_example_runs(tmp_path):
    text = (REPO / "README.md").read_text()
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(REPO / "python")})
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "invite.png").is_file()
    assert "ink_box" in r.stdout


def _dict_results():
    photo = dd.load_image(PHOTO, density=0.25)
    layer = dd.Layer(64, 64, background="white")
    return {
        "palette": dd.palette(photo),
        "facts": dd.facts(layer),
        "contrast": dd.contrast(layer, layer),
        "fonts": dd.fonts()[0],
        "font.info": dd.font("Inter").info(),
        "bath.info": dd.marble_bath(extent=(100, 100)).info(),
        "text_layout": dd.text_layout("Hi", font_size=20),
        "text_paths": dd.text_paths("Hi", font_size=20),
        "guilloche": dd.Layer(300, 200).guilloche(shape="certificate", size=20, _inch=100),
    }


def test_ops_that_return_dicts_name_their_keys():
    specs = {s["name"]: s for s in _ops.ops()}
    for name, result in _dict_results().items():
        missing = [k for k in result if f"'{k}'" not in specs[name]["doc"]]
        assert not missing, f"{name}() doc does not name {missing}"


def test_generated_signatures_parse_as_python():
    import ast

    for spec in _ops.ops():
        sig = docs._call(spec)
        # Convert call-like display (layer.op(...)) into a def signature to check syntax and duplicate args.
        params = sig[sig.index("("):]
        ast.parse(f"def _f{params}: pass")


def test_flip_dot_uses_standard_angle_units():
    f = dd.Field(np.eye(4, dtype=np.float32), extent=(0, 0, 64, 64))
    a = dd.Layer(64, 64, background="black").flip_dot(f, pitch=16, angle="45deg", seed=1)
    b = dd.Layer(64, 64, background="black").flip_dot(f, pitch=16, angle=np.pi / 4, seed=1)
    np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_every_generated_signature_parses_as_python():
    import ast

    for spec in _ops.ops():
        call = docs._call(spec)
        args = call[call.index("(") + 1:call.rindex(")")]
        try:
            ast.parse(f"def f({args}): pass")
        except SyntaxError as e:  # pragma: no cover - the message is the point
            raise AssertionError(f"{spec['name']}: {call}: {e}") from e
    for page in docs.pages().values():
        for line in page.splitlines():
            if line.startswith("| `") and "(" in line.split("`")[1]:
                sig = line.split("`")[1]
                name, _, rest = sig.partition("(")
                if rest.endswith(")") and rest != "...)":  # (...): a native verb without a signature
                    ast.parse(f"def f({rest[:-1]}): pass")


def test_every_op_says_what_it_returns():
    for spec in _ops.ops():
        assert docs.returns(spec), spec["name"]
        assert f"Returns {docs.returns(spec)}." in docs.op_markdown(spec)


def test_p5_page_lists_the_canvas_forms_of_op_names():
    page = docs.p5_markdown()
    for verb in ("erase", "noise", "text"):
        assert f"| `{verb}(" in page, verb
