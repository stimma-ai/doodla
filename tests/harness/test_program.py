import json

import numpy as np
import pytest

import doodla as dd


@dd.program(size=("5in", "7in"))
def card(p, title: str = "Hi", ink: dd.Color = "#1b1b3a", radius: float = dd.prop(4.0, min=0, max=50, doc="Blur."),
         tags: list[str] = [], seed: int = 7):  # noqa: B006
    glow = p.layer("glow", blend="screen", opacity=0.5)
    paper = p.layer("paper")
    glow.blur(radius)
    if title == "boom":
        raise ValueError("kaboom")
    _ = (paper, ink, tags)


@dd.program(size=(1000, 500))
def plain(p, n: int = 3):
    p.blur(n)


def test_sizes_and_units():
    assert card.size == pytest.approx((360, 504))
    assert card.inch == 72
    assert plain.inch == 100  # long edge is ten inches
    from doodla.program import parse_size

    assert parse_size("a4")[:2] == pytest.approx((595.28, 841.89))
    assert parse_size("a5 landscape")[:2] == pytest.approx((595.28, 419.53))
    assert parse_size("210mm")[0] == pytest.approx(595.28, abs=0.01)
    with pytest.raises(ValueError, match="unknown unit"):
        parse_size(("5furlong", 3))


def test_props_schema_is_plain_data():
    schema = dd.props(card)
    json.dumps(schema)
    by = {e["name"]: e for e in schema}
    assert by["title"]["type"] == "str" and by["title"]["default"] == "Hi"
    assert by["ink"]["type"] == "color"
    assert by["radius"]["min"] == 0 and by["radius"]["max"] == 50 and by["radius"]["doc"] == "Blur."
    assert by["tags"]["type"] == "list[str]"
    assert by["seed"]["default"] == 7
    assert by["t"]["type"] == "float"  # always available


def test_prop_checking():
    with pytest.raises(TypeError, match="Did you mean 'title'"):
        dd.render(card, {"titel": "x"}, width=64)
    with pytest.raises(ValueError, match="between 0 and 50"):
        dd.render(card, {"radius": 99}, width=64)
    v = card.resolve({"radius": "2.5", "tags": "a,b"})
    assert v["radius"] == 2.5 and v["tags"] == ["a", "b"]


def test_render_density_options():
    assert dd.render(card, width=360).size == (360, 504)
    assert dd.render(card, dpi=72).size == (360, 504)
    assert dd.render(card, density=0.5).size == (180, 252)
    assert max(dd.render(plain).size) == 1024


def test_layers_facts_and_warnings():
    img = dd.render(card, width=200)
    assert list(img.layers) == ["glow", "paper"]
    assert "glow" in img.facts["layers"]
    assert "layer 'paper' drew nothing" in img.warnings
    assert img.timings["total_ms"] > 0
    only = dd.render(card, width=200, only="glow")
    assert only.size == img.size
    with pytest.raises(ValueError, match="Did you mean 'glow'"):
        dd.render(card, width=200, only="glwo")


def test_unused_prop_warning():
    @dd.program(size=(100, 100))
    def prog(p, used: int = 1, idle: int = 2):
        p.blur(used)

    img = dd.render(prog, width=32)
    assert img.warnings[0] == "prop 'idle' is never used by the program"
    assert not any("used" in w and "idle" not in w for w in img.warnings)


def test_errors_point_at_the_program_line():
    with pytest.raises(dd.ProgramError, match=r"test_program.py:\d+ in card: ValueError: kaboom") as e:
        dd.render(card, {"title": "boom"}, width=32)
    assert 'raise ValueError("kaboom")' in str(e.value)


def test_region_crops_in_document_units():
    img = dd.render(plain, width=1000, region=(100, 50, 200, 100))
    assert img.size == (200, 100)
    assert img.layer.extent == pytest.approx((100, 50, 200, 100))


def test_fields_inside_programs_use_the_canvas_grid():
    seen = {}

    @dd.program(size=(400, 200))
    def prog(p):
        f = dd.noise(scale=50)
        seen["extent"] = f.extent

    dd.render(prog, width=200)
    assert seen["extent"] == pytest.approx((0, 0, 400, 200))


def test_seed_reaches_ops():
    @dd.program(size=(100, 100))
    def prog(p, seed: int = 1):
        a = dd.noise(scale=20).numpy()
        p.blur(0)
        seen.append(a)

    seen: list = []
    dd.render(prog, width=64, seed=1)
    dd.render(prog, width=64, seed=1)
    dd.render(prog, width=64, seed=2)
    assert np.array_equal(seen[0], seen[1])
    assert not np.array_equal(seen[0], seen[2])


def test_save_png_and_jpeg(tmp_path):
    img = dd.render(card, width=100)
    a = img.save(tmp_path / "a.png")
    b = img.save(tmp_path / "b.jpg", quality=80)
    c = img.save(tmp_path / "c.png", bits=16)
    assert a.stat().st_size > 0 and b.read_bytes()[:2] == b"\xff\xd8" and c.stat().st_size > 0
    with pytest.raises(ValueError, match="png or .jpg"):
        img.save(tmp_path / "d.gif")


def test_program_from_path(tmp_path):
    src = tmp_path / "prog.py"
    src.write_text(
        "import doodla as dd\n\n@dd.program(size=(100, 50))\ndef main(p, k: float = 1.0):\n    p.blur(k)\n"
        "    raise RuntimeError('line six')\n"
    )
    assert [e["name"] for e in dd.props(str(src))] == ["k", "seed", "t"]
    with pytest.raises(dd.ProgramError, match=r"prog.py:6 in main: RuntimeError: line six"):
        dd.render(str(src), width=20)


def _doc_pattern(surface):
    """A pattern computed from document positions, so any region of it agrees."""
    x0, y0, w, h = surface.extent
    d = surface.density
    ys = y0 + (np.arange(round(h * d)) + 0.5) / d
    xs = x0 + (np.arange(round(w * d)) + 0.5) / d
    v = (0.5 + 0.5 * np.sin(xs[None, :] / 7.0) * np.cos(ys[:, None] / 11.0)).astype(np.float32)
    return dd.Layer.from_numpy(np.stack([v, 1 - v, v * v, np.ones_like(v)], -1), density=d)


def test_region_matches_the_full_render():
    @dd.program(size=(400, 300))
    def prog(p):
        g = p.layer("n")
        dd._native.composite(g, _doc_pattern(g))
        g.blur(3)

    full = dd.render(prog, density=1).numpy()
    part = dd.render(prog, density=1, region=(150, 100, 60, 40))
    assert part.size == (60, 40)
    assert part.layer.extent == pytest.approx((150, 100, 60, 40))
    assert np.allclose(part.numpy(), full[100:140, 150:210], atol=2e-3)
    big = dd.render(prog, density=2, region=(150, 100, 60, 40))
    assert big.size == (120, 80)


@pytest.mark.xfail(reason="noise samples from the field's own corner, not its document position", strict=False)
def test_fields_in_a_region_match_the_full_render():
    @dd.program(size=(400, 300))
    def prog(p, seed: int = 5):
        g = p.layer("n")
        arr = dd.noise(scale=40).numpy()
        dd._native.composite(g, dd.Layer.from_numpy(np.stack([arr, arr, arr, np.ones_like(arr)], -1),
                                                     density=g.density))

    full = dd.render(prog, density=1).numpy()
    part = dd.render(prog, density=1, region=(150, 100, 60, 40))
    assert np.allclose(part.numpy(), full[100:140, 150:210], atol=2e-3)
