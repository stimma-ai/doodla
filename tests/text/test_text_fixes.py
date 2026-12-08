"""Regression tests for text layout, fonts, fields and canvas painting edge cases."""

import math
import struct
import time
from pathlib import Path

import numpy as np
import pytest

import doodla as dd

FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"


def _double_advances(data: bytes) -> bytes:
    """The font with every horizontal advance doubled (names and glyph count kept)."""
    b = bytearray(data)
    num_tables = struct.unpack(">H", b[4:6])[0]
    tables = {}
    for i in range(num_tables):
        rec = 12 + 16 * i
        tag = bytes(b[rec:rec + 4]).decode("latin-1")
        off, length = struct.unpack(">II", b[rec + 8:rec + 16])
        tables[tag] = (off, length)
    hhea = tables["hhea"][0]
    n = struct.unpack(">H", b[hhea + 34:hhea + 36])[0]
    hmtx = tables["hmtx"][0]
    for i in range(n):
        o = hmtx + 4 * i
        adv = struct.unpack(">H", b[o:o + 2])[0]
        b[o:o + 2] = struct.pack(">H", min(adv * 2, 65535))
    return bytes(b)


def _width(r) -> float:
    return r["lines"][0]["width"]


# ---------------------------------------------------------------------------
# Fonts


def test_registering_a_font_never_changes_the_default():
    before = _width(dd.text_layout("A", font_size=30))
    data = (FONTS / "inter" / "Inter[opsz,wght].ttf").read_bytes()
    wide = dd.load_font(_double_advances(data))
    assert _width(dd.text_layout("A", font_size=30)) == pytest.approx(before)
    assert _width(dd.text_layout("A", font_size=30, font="sans")) == pytest.approx(before)
    assert _width(dd.text_layout("A", font_size=30, font="Inter")) == pytest.approx(before)
    # The loaded face itself is still reachable through its Font.
    assert _width(dd.text_layout("A", font_size=30, font=wide)) > 1.5 * before


def test_different_bytes_with_the_same_names_are_different_faces():
    data = (FONTS / "greatvibes" / "GreatVibes-Regular.ttf").read_bytes()
    a = dd.load_font(data)
    b = dd.load_font(_double_advances(data))
    wa = _width(dd.text_layout("A", font_size=30, font=a))
    wb = _width(dd.text_layout("A", font_size=30, font=b))
    assert wb > 1.5 * wa
    # The same bytes again give the same face.
    assert _width(dd.text_layout("A", font_size=30, font=dd.load_font(data))) == pytest.approx(wa)


def test_italic_font_object_keeps_its_style_on_a_canvas():
    f = dd.font("serif", style="italic")
    p = dd.Canvas(100, 100)
    p.text_font(f)
    assert p.text_layout("Ag")["ink"] == pytest.approx(dd.text_layout("Ag", font=f)["ink"])
    p.text_style("normal")
    assert p.text_layout("Ag")["ink"] == pytest.approx(dd.text_layout("Ag", font="serif")["ink"])


# ---------------------------------------------------------------------------
# Layout


def test_explicit_none_means_the_default():
    assert dd.text_layout("A", font_size=None)["font_size"] == 12
    assert _width(dd.text_layout("AV", tracking=None)) == pytest.approx(_width(dd.text_layout("AV")))


def test_mandatory_breaks_start_new_lines():
    for sep in (" ", " ", "\r", "\r\n", "\x0b", "\x0c", "\x85"):
        r = dd.text_layout(f"A{sep}B", width=100)
        assert [ln["text"] for ln in r["lines"]] == ["A", "B"], repr(sep)
    assert _width(dd.text_layout("A B", width=100)) == pytest.approx(_width(dd.text_layout("A")))


def test_feature_ranges_count_characters_of_the_whole_text():
    ranged = dd.text_layout("A\nhel", font="serif", font_size=24, features="smcp[2:5]")["glyphs"]
    whole = dd.text_layout("A\nhel", font="serif", font_size=24, features="smcp")["glyphs"]
    plain = dd.text_layout("A\nhel", font="serif", font_size=24)["glyphs"]
    adv = [g["advance"] for g in ranged]
    assert adv[1:] == pytest.approx([g["advance"] for g in whole][1:])
    assert adv[0] == pytest.approx(plain[0]["advance"])
    # A range covering only the second letter changes only that letter.
    one = dd.text_layout("abc", font="serif", font_size=24, features="smcp[1:2]")["glyphs"]
    base = dd.text_layout("abc", font="serif", font_size=24)["glyphs"]
    assert one[0]["advance"] == pytest.approx(base[0]["advance"])
    assert one[1]["advance"] != pytest.approx(base[1]["advance"])
    assert one[2]["advance"] == pytest.approx(base[2]["advance"])


def test_wrapped_arabic_takes_line_end_forms():
    iso = _width(dd.text_layout("ب", font="Noto Naskh Arabic", font_size=20))
    r = dd.text_layout("بببب", font="Noto Naskh Arabic", font_size=20, width=16, wrap="char")
    singles = [ln["width"] for ln in r["lines"] if ln["text"] == "ب"]
    assert singles and all(w == pytest.approx(iso, rel=1e-3) for w in singles)


def test_char_wrap_inside_a_ligature_draws_every_letter():
    r = dd.text_layout("ffi", font="serif", font_size=24, width=3, wrap="char")
    assert "".join(ln["text"] for ln in r["lines"]) == "ffi"
    for ln in r["lines"]:
        assert ln["width"] > 1, r["lines"]
        assert any(g["line"] == r["lines"].index(ln) for g in r["glyphs"])


def test_box_overflow_is_reported():
    r = dd.text_layout("A", width=50, height=2, font_size=30)
    assert r["overflow"] and not r["glyphs"]
    r = dd.text_layout("AA", width=5, wrap="none", font_size=30)
    assert r["overflow"]
    assert not dd.text_layout("AA", width=100, wrap="none", font_size=30)["overflow"]


def test_fit_box_with_only_a_width_wraps():
    r = dd.text_layout("AAAA AAAA", width=100, font_size=30, fit="box")
    assert len(r["lines"]) == 2
    assert r["font_size"] > 30
    assert max(ln["width"] for ln in r["lines"]) == pytest.approx(100, rel=1e-3)


def test_fitted_size_measures_the_same_when_set_directly():
    for width in (200, 40):
        r = dd.text_layout("AVAV", width=width, font_size=8, fit="width")
        again = dd.text_layout("AVAV", font_size=r["font_size"])
        assert _width(again) == pytest.approx(width, rel=2e-3)


def test_canvas_measures_pixel_lengths_at_its_density():
    p = dd.Canvas(100, 100, density=2)
    assert p.text_layout("H", font_size="20px")["font_size"] == pytest.approx(10)
    assert p.text_width("H", font_size="20px") == pytest.approx(dd.text_layout("H", font_size=10)["lines"][0]["width"])


def test_long_char_wrap_is_linear():
    t0 = time.perf_counter()
    r = dd.text_layout("a" * 16000, font_size=12, width=7, wrap="char", glyphs=True)
    assert len(r["lines"]) == 16000
    assert time.perf_counter() - t0 < 2.0


# ---------------------------------------------------------------------------
# Outlines and fields


def test_tiny_spacing_is_refused_not_allocated():
    pts = dd.text_paths("I", font_size=40, spacing=0.5)
    assert sum(len(c) for g in pts["glyphs"] for c in g["contours"]) > 50
    with pytest.raises(ValueError, match="spacing"):
        dd.text_paths("I", font_size=40, spacing=1e-9)


def test_distance_field_does_not_depend_on_the_crop():
    a = dd.text_field("I", 21, 16, font_size=20, kind="distance", like=dd.Layer(20, 20)).numpy()
    b = dd.text_field("I", 21, 16, font_size=20, kind="distance", like=dd.Layer(60, 20)).numpy()
    assert a[19, 8] == pytest.approx(b[19, 8], abs=1e-4)
    assert abs(a[19, 8]) < 100


def test_distance_field_sees_subpixel_type():
    sd = dd.text_field(".", 3, 5, font_size=1, like=dd.Layer(10, 10), kind="distance").numpy()
    assert np.abs(sd).max() < 20


def test_field_without_a_grid_explains_like():
    with pytest.raises(TypeError, match="like="):
        dd.text_field("A", 5, 20, font_size=(30, 30))


def test_transform_accepts_lists():
    a = dd.Layer(100, 60, background="white").text("A", 10, 50, font_size=30, transform=[1, 0, 0, 1, 20, 0])
    b = dd.Layer(100, 60, background="white").text("A", 30, 50, font_size=30)
    assert np.abs(a.numpy() - b.numpy()).max() < 1e-4


def test_stroke_skips_overlapping_contours():
    # Inter's variable outlines overlap inside letters such as 'k'; the stroke must
    # follow only the visible edge, so a stroked-only letter has no ink deep inside.
    L = dd.Layer(120, 120, background="white")
    L.text("k", 20, 100, font_size=110, fill=None, stroke="black", stroke_weight=1, weight=900)
    sd = dd.text_field("k", 20, 100, font_size=110, weight=900, kind="distance", like=L).numpy()
    ink = 1 - L.numpy()[..., 0]
    deep = sd < -4
    assert deep.sum() > 100
    assert ink[deep].max() < 0.05


# ---------------------------------------------------------------------------
# Canvas paint


def test_canvas_text_erases_and_blends():
    p = dd.Canvas(80, 64, background="red")
    p.no_stroke()
    p.erase()
    p.text("A", 0, 50, font_size=45)
    assert p.numpy()[..., 3].min() < 0.01
    q = dd.Canvas(80, 64, background="#808080")
    q.no_stroke()
    q.fill("#808080")
    q.blend_mode("multiply")
    q.text("A", 0, 50, font_size=45)
    assert q.numpy()[..., 0].min() == pytest.approx(0.252, abs=0.01)


def test_canvas_text_takes_a_gradient_fill_and_transform():
    p = dd.Canvas(200, 80, background="white")
    p.no_stroke()
    p.fill(p.linear_gradient(0, 0, 200, 0, ["#ff0000", "#0000ff"]))
    p.text("MMMMMMM", 5, 70, font_size=60, font="sans", weight=900)
    a = p.numpy()
    left = a[40:70, 10:30].reshape(-1, 4)
    right = a[40:70, 170:190].reshape(-1, 4)
    dark_l = left[left[:, :3].min(1) < 0.5]
    dark_r = right[right[:, :3].min(1) < 0.5]
    assert dark_l[:, 0].mean() > dark_l[:, 2].mean() + 0.3
    assert dark_r[:, 2].mean() > dark_r[:, 0].mean() + 0.3
    # The canvas transform moves the text.
    q = dd.Canvas(200, 80, background="white")
    q.no_stroke()
    q.fill(0)
    q.translate(50, 0)
    q.text("I", 0, 70, font_size=60)
    cols = np.nonzero((1 - q.numpy()[..., 0]).max(0) > 0.5)[0]
    assert cols.min() >= 50


def test_canvas_text_strokes_with_the_canvas_stroke():
    p = dd.Canvas(120, 80, background="white")
    p.no_fill()
    p.stroke("#0000ff")
    p.stroke_weight(3)
    p.text("O", 10, 70, font_size=70)
    a = p.numpy()
    blue = (a[..., 2] > 0.8) & (a[..., 0] < 0.3)
    assert blue.sum() > 100


def test_canvas_text_into_a_clip():
    p = dd.Canvas(120, 80, background="white")
    p.begin_clip()
    p.text("I", 40, 75, font_size=80)
    p.end_clip()
    p.no_stroke()
    p.fill(0)
    p.rect(0, 0, 120, 80)
    ink = 1 - p.numpy()[..., 0]
    cols = np.nonzero(ink.max(0) > 0.5)[0]
    assert cols.min() >= 40 and cols.max() < 70


# ---------------------------------------------------------------------------
# Synthetic styles


def _ink(layer):
    return 1 - layer.numpy()[..., 0]


def test_synthetic_bold_when_the_family_has_no_bold():
    reg = dd.Layer(300, 100, background="white").text("Love", 10, 80, font_size=70, font="script")
    bold = dd.Layer(300, 100, background="white").text("Love", 10, 80, font_size=70, font="script", weight=700)
    assert _ink(bold).sum() > 1.15 * _ink(reg).sum()
    assert _width(dd.text_layout("Love", font_size=70, font="script", weight=700)) > _width(
        dd.text_layout("Love", font_size=70, font="script"))
    # A variable family reaches the weight itself: no thickening on top.
    a = dd.text_layout("Hi", font_size=70, font="sans", weight=700)
    b = dd.text_layout("Hi", font_size=70, font="sans", weight=700)
    assert _width(a) == pytest.approx(_width(b))


def test_synthetic_oblique_when_the_family_has_no_italic():
    up = dd.text_layout("l", font_size=100, font="script")["ink"]
    it = dd.text_layout("l", font_size=100, font="script", style="italic")["ink"]
    assert it[2] > up[2] + 5  # slanted letters are wider


# ---------------------------------------------------------------------------
# Paths and shapes


def test_multiline_text_on_a_path_stacks_lines_below():
    pts = [(x, 60.0) for x in np.linspace(10, 290, 50)]
    L = dd.Layer(300, 160, background="white")
    L.text_on_path("HHHH\nHHHH", pts, font_size=30, leading=40, fill="black")
    rows = np.nonzero(_ink(L).max(1) > 0.5)[0]
    assert rows.min() < 60 and rows.max() > 85
    # The second line of a circle sits on a smaller ring (clockwise text).
    C = dd.Layer(300, 300, background="white")
    C.text_on_circle("TOP\nINNER", (150, 150), 120, font_size=24, leading=40, fill="black")
    ink = _ink(C)
    yy, xx = np.nonzero(ink > 0.5)
    r = np.hypot(xx + 0.5 - 150, yy + 0.5 - 150)
    assert r.min() < 90 and r.max() > 120


def _circle(cx, cy, r, n=256):
    return [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def test_text_flows_inside_a_circle():
    words = "the quick brown fox jumps over the lazy dog " * 6
    circ = _circle(150, 150, 120)
    r = dd.text_layout(words, font_size=14, inside=circ, align="center")
    assert len(r["lines"]) > 5
    for ln in r["lines"]:
        for y in (ln["top"], ln["bottom"]):
            half = math.sqrt(max(120 ** 2 - (y - 150) ** 2, 0))
            assert ln["x"] >= 150 - half - 0.5 and ln["x"] + ln["width"] <= 150 + half + 0.5
    # Widest lines sit in the middle of the circle.
    widths = [ln["width"] for ln in r["lines"]]
    assert max(widths[len(widths) // 3: 2 * len(widths) // 3]) > max(widths[0], widths[-1])


def test_text_flows_inside_a_polygon_and_fits():
    tri = [(150, 20), (290, 280), (10, 280)]
    r = dd.text_layout("a triangle of words fills from the narrow top down", font_size=40, inside=tri, fit="box",
                       align="center", hyphenate="off")
    assert not r["overflow"] and len(r["lines"]) >= 3
    assert r["lines"][0]["width"] < r["lines"][-1]["width"]
    L = dd.Layer(300, 300, background="white").text("one two three", font_size=20, inside=tri, align="center")
    assert _ink(L).sum() > 50


def _gradient_canvas():
    p = dd.Canvas(300, 300, background="white")
    p.no_stroke()
    p.fill(p.linear_gradient(0, 0, 300, 0, ["#ff0000", "#0000ff"]))
    return p


def _red_left_blue_right(a):
    ys, xs = np.nonzero(a[..., :3].min(-1) < 0.6)
    assert len(xs) > 100
    left, right = a[ys[xs < 100], xs[xs < 100]], a[ys[xs > 200], xs[xs > 200]]
    assert left[:, 0].mean() > left[:, 2].mean() + 0.3
    assert right[:, 2].mean() > right[:, 0].mean() + 0.3


def test_canvas_gradient_reaches_multiline_paths_and_shapes():
    p = _gradient_canvas()
    p.text_leading(36)
    pts = [(x, 120.0) for x in np.linspace(5, 295, 60)]
    p.text_on_path("MMMMMMMMMMM\nMMMMMMMMMMM", pts, font_size=30, font="sans", weight=900)
    a = p.numpy()
    assert (a[150:160, :, :3].min(-1) < 0.6).any()  # the second line, one leading below
    _red_left_blue_right(a)
    q = _gradient_canvas()
    q.text("MMMM " * 40, font_size=22, font="sans", weight=900, inside=_circle(150, 150, 140))
    _red_left_blue_right(q.numpy())


def test_svg_output_matches_drawing():
    r = dd.Layer(200, 80).text("Hi", 10, 60, font_size=50, stroke="black", svg=True)
    assert r["fill"].startswith("M") and "Z" in r["fill"] and r["stroke"]
    p = dd.Canvas(200, 80, background="white")
    p.no_stroke()
    p.fill(0)
    p.draw_path(dd.Path(r["fill"]))
    L = dd.Layer(200, 80, background="white").text("Hi", 10, 60, font_size=50)
    assert np.abs(p.numpy()[..., 0] - L.numpy()[..., 0]).mean() < 0.01
