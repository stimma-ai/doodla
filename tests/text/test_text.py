import numpy as np
import pytest

import doodla as dd


def ink(layer):
    """Alpha-weighted darkness of a white-background layer."""
    a = layer.numpy()
    return 1.0 - a[..., :3].mean(-1)


def test_text_draws_ink_where_expected():
    L = dd.Layer(200, 60, density=1, background="white")
    L.text("Hello", 10, 40, size=30)
    d = ink(L)
    ys, xs = np.nonzero(d > 0.5)
    assert xs.min() >= 10 and xs.max() < 100
    assert ys.max() <= 41 and ys.min() >= 10


def test_layout_reports_lines_glyphs_and_bounds():
    r = dd.text_layout("the quick brown fox jumps over the lazy dog", 10, 20, 120, size=14)
    assert len(r["lines"]) >= 3
    assert all(ln["width"] <= 120 + 1e-6 for ln in r["lines"])
    x, y, w, h = r["bounds"]
    assert x >= 10 - 1e-6 and w <= 120 + 1e-6
    ix, iy, iw, ih = r["ink"]
    assert iy >= y - 1 and iy + ih <= y + h + 1
    assert r["glyphs"][0]["text"] == "t"
    assert "".join(g["text"] for g in r["glyphs"] if g["line"] == 0).startswith("the quick")


def test_fit_width_and_box():
    r = dd.text_layout("POSTER", 0, 0, 300, size=10, fit="width")
    assert abs(r["lines"][0]["width"] - 300) < 1e-3
    r = dd.text_layout("many words that must fit in the box", 0, 0, 100, 60, size=10, fit="box")
    x, y, w, h = r["bounds"]
    assert h <= 60 + 1e-6 and not r["overflow"] and r["size"] > 8


def test_features_change_shapes():
    plain = dd.text_layout("Hello", size=20, font="serif")
    caps = dd.text_layout("Hello", size=20, font="serif", features="small_caps")
    assert caps["ink"][3] < plain["ink"][3] - 1  # small caps are shorter than ascenders
    lining = dd.text_layout("3479", size=20, font="serif", features="lining_figures")
    old = dd.text_layout("3479", size=20, font="serif", features="oldstyle_figures")
    assert old["ink"][1] + old["ink"][3] > lining["ink"][1] + lining["ink"][3] + 1  # oldstyle figures descend


def test_unknown_font_and_feature_errors_help():
    with pytest.raises(ValueError, match="Inter"):
        dd.text_layout("x", font="Intr")
    with pytest.raises(ValueError, match="small_caps"):
        dd.text_layout("x", features="smallcaps")


def test_font_object_and_info():
    f = dd.font("serif", weight=600, style="italic")
    info = f.info()
    assert info["family"] == "EB Garamond" and info["italic"]
    assert "smcp" in info["features"]
    a = dd.text_layout("Ag", font=f, size=40)
    b = dd.text_layout("Ag", font="serif", size=40)
    assert a["ink"] != b["ink"]


def test_load_font_from_bytes_registers_family():
    from pathlib import Path

    p = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "greatvibes" / "GreatVibes-Regular.ttf"
    f = dd.load_font(p)
    assert f.info()["family"] == "Great Vibes"
    assert any(x["family"] == "Great Vibes" for x in dd.fonts())


def test_text_field_kinds():
    like = dd.Layer(200, 100, density=1)
    cov = dd.text_field("I", 80, 90, size=100, like=like).numpy()
    sd = dd.text_field("I", 80, 90, size=100, like=like, kind="distance").numpy()
    assert cov.max() > 0.99
    inside = cov > 0.99
    assert (sd[inside] < 0).all() and (sd[cov == 0] > 0).all()
    bevel = dd.text_field("I", 80, 90, size=100, like=like, kind="bevel", spread=3).numpy()
    assert 0.99 <= bevel.max() <= 1.0 and bevel[cov == 0].max() == 0


def test_canvas_verbs_keep_p5_state():
    c = dd.Canvas(200, 100)
    c.text_size(20)
    c.text_font("mono")
    c.text_align("center", "center")
    assert c.text_size() == 20
    assert c.text_align() == {"horizontal": "center", "vertical": "center"}
    w = c.text_width("abcd")
    assert abs(w - 2 * c.text_width("ab")) < 1e-6  # monospaced
    b = c.text_bounds("hello", 100, 50)
    assert abs(b["x"] + b["w"] / 2 - 100) < 1e-6
    assert abs(b["y"] + b["h"] / 2 - 50) < 1e-6
    assert c.text_ascent() > 0 and c.text_descent() > 0
    assert len(c.text_to_points("O", 50, 80, spacing=2)) > 20


def test_text_on_circle_and_path_draw():
    L = dd.Layer(200, 200, background="white")
    L.text_on_circle("AROUND THE CIRCLE", 100, 100, 70, size=14)
    d = ink(L)
    assert d[:60].max() > 0.5 and d[60:140, 60:140].max() < 0.1
    P = dd.Layer(200, 100, background="white")
    pts = [(x, 60 + 20 * np.sin(x / 20)) for x in np.linspace(0, 200, 100)]
    P.text_on_path("wavy text here", pts, size=16, align="center")
    assert ink(P).max() > 0.5


def test_stroke_only_text():
    L = dd.Layer(100, 60, background="white")
    L.text("O", 20, 50, size=50, fill=None, stroke="black", stroke_weight=2)
    d = ink(L)
    # The counter of the O stays white.
    r = dd.text_layout("O", 20, 50, size=50)
    x, y, w, h = r["ink"]
    assert d[int(y + h / 2), int(x + w / 2)] < 0.05
    assert d.max() > 0.5
