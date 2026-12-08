"""Chinese, Japanese and Korean text: lazy fonts from the optional data package,
regional forms by language, line breaking without spaces, and the warning when the
package is missing."""

import math
import os

import numpy as np
import pytest

import doodla as dd
from doodla.families import text as text_family


def _fonts_available() -> bool:
    files = text_family._cjk_font_files()
    return bool(files and "sans" in files and "serif" in files)


if not _fonts_available():
    if os.environ.get("DOODLA_REQUIRE_CJK_FONTS"):
        raise RuntimeError("the CJK fonts are required here: run packages/doodla-fonts-cjk/fetch_fonts.py")
    pytest.skip("CJK fonts not fetched (packages/doodla-fonts-cjk/fetch_fonts.py)", allow_module_level=True)


def fonts_of(text, **kw):
    r = dd.text_layout(text, font_size=kw.pop("size", 20), **kw)
    return {g["text"]: g["font"] for g in r["glyphs"]}, r


# ---------------------------------------------------------------------------
# Fallback selection and language hints


def test_cjk_falls_back_and_latin_stays_in_the_primary_font():
    fonts, r = fonts_of("Hello 世界。Year 2026")
    assert not any(g["missing"] for g in r["glyphs"])
    assert fonts["H"] == "Inter"
    assert fonts["Y"] == "Inter"
    assert fonts["2"] == "Inter"
    assert fonts["世"] == "Noto Sans CJK SC"
    # Fullwidth punctuation after Chinese characters stays in the CJK face.
    assert fonts["。"] == "Noto Sans CJK SC"


@pytest.mark.parametrize("lang, family", [
    ("", "Noto Sans CJK SC"),
    ("zh", "Noto Sans CJK SC"),
    ("zh-CN", "Noto Sans CJK SC"),
    ("zh-Hant", "Noto Sans CJK TC"),
    ("zh-TW", "Noto Sans CJK TC"),
    ("zh-HK", "Noto Sans CJK HK"),
    ("ja", "Noto Sans CJK JP"),
    ("ko", "Noto Sans CJK KR"),
])
def test_lang_picks_the_regional_face(lang, family):
    fonts, _ = fonts_of("骨直角", lang=lang)
    assert set(fonts.values()) == {family}


def test_kana_and_hangul_imply_japanese_and_korean():
    fonts, _ = fonts_of("東京へようこそ")
    assert fonts["東"] == "Noto Sans CJK JP"
    fonts, _ = fonts_of("大韓民國 한국어")
    assert fonts["大"] == "Noto Sans CJK KR"
    # An explicit hint wins over what the text implies.
    fonts, _ = fonts_of("東京へようこそ", lang="zh-Hans")
    assert fonts["東"] == "Noto Sans CJK SC"
    # Each paragraph is read on its own.
    fonts, _ = fonts_of("海です\n海입니다")
    r = dd.text_layout("海です\n海입니다", font_size=20)
    seas = [g["font"] for g in r["glyphs"] if g["text"] == "海"]
    assert seas == ["Noto Sans CJK JP", "Noto Sans CJK KR"]


def test_serif_generics_pick_the_serif_design():
    for font in ("serif", "display", "EB Garamond"):
        fonts, _ = fonts_of("春节快乐", font=font)
        assert set(fonts.values()) == {"Noto Serif CJK SC"}, font
    for font in ("sans", "mono"):
        fonts, _ = fonts_of("春节快乐", font=font)
        assert set(fonts.values()) == {"Noto Sans CJK SC"}, font


def _ink(lang, ch="骨", font="sans"):
    c = dd.Canvas(64, 64, density=1, background="white")
    c.fill(0)
    c.text_font(font, 56, lang=lang)
    c.text(ch, 4, 54)
    return c.numpy()[..., 0]


def test_regional_forms_draw_differently():
    sc, jp, kr = _ink("zh-Hans"), _ink("ja"), _ink("ko")
    assert np.abs(sc - jp).mean() > 0.01
    assert np.abs(_ink("zh-Hans", font="serif") - _ink("ja", font="serif")).mean() > 0.01
    # The same region draws the same.
    assert np.abs(sc - _ink("zh-CN")).max() == 0
    assert kr.min() < 0.5


def test_canvas_lang_state_and_weights():
    c = dd.Canvas(200, 80)
    assert c.text_lang() == ""
    c.text_lang("ja")
    assert c.text_lang() == "ja"
    r = c.text_layout("骨")
    assert r["glyphs"][0]["font"] == "Noto Sans CJK JP"
    c.push()
    c.text_font("serif", lang="ko")
    assert c.text_layout("骨")["glyphs"][0]["font"] == "Noto Serif CJK KR"
    c.pop()
    assert c.text_lang() == "ja"
    # Variable weights reach the CJK faces.
    thin = dd.text_paths("永", font_size=40, weight=100)
    black = dd.text_paths("永", font_size=40, weight=900)

    def area(r):
        tot = 0.0
        for g in r["glyphs"]:
            for ct in g["contours"]:
                p = np.asarray(ct)
                tot += 0.5 * (p[:, 0] @ np.roll(p[:, 1], 1) - p[:, 1] @ np.roll(p[:, 0], 1))
        return abs(tot)

    assert area(black) > 2.0 * area(thin)


# ---------------------------------------------------------------------------
# Line breaking

NO_START = set("、。，．・：；？！ー」』）〕］｝〉》ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ々")
NO_END = set("「『（〔［｛〈《")

JA = ("吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所で"
      "ニャーニャー泣いていた事だけは記憶している。「吾輩はここで始めて人間というものを見た。」しかも"
      "あとで聞くとそれは書生という人間中で一番獰悪な種族であったそうだ。")
ZH = ("春节是中国最重要的传统节日。人们在除夕夜团聚，吃年夜饭、贴春联、放鞭炮，"
      "迎接新的一年。「恭喜发财！」「新年快乐！」孩子们收到红包，（压岁钱）寓意平安。")


@pytest.mark.parametrize("text", [JA, ZH])
@pytest.mark.parametrize("width", [77, 100, 131, 160, 203])
@pytest.mark.parametrize("align", ["left", "justify"])
def test_wraps_without_spaces_and_keeps_kinsoku(text, width, align):
    r = dd.text_layout(text, width=width, font_size=12, align=align)
    lines = [ln["text"] for ln in r["lines"]]
    assert len(lines) > 3
    assert "".join(lines) == text
    for ln in r["lines"]:
        assert ln["width"] <= width + 1e-6
    for a, b in zip(lines, lines[1:]):
        assert b[0] not in NO_START, (a, b)
        assert a[-1] not in NO_END, (a, b)
    if align == "justify":
        # Every line but the last ends flush with the box.
        for ln in r["lines"][:-1]:
            assert ln["width"] == pytest.approx(width, abs=1e-6)
        # And the gaps are opened evenly between characters.
        g = [x for x in r["glyphs"] if x["line"] == 0]
        steps = np.diff([x["x"] for x in g])
        assert steps.max() - steps.min() < 0.25 * 12


def test_mixed_latin_and_cjk_wraps_at_words_and_characters():
    text = "doodla 把 p5 的绘图方式带到 Python 里，program 可以 render 出 print-ready 的 PNG。"
    r = dd.text_layout(text, width=120, font_size=12)
    assert "".join(ln["text"] for ln in r["lines"]).replace(" ", "") == text.replace(" ", "")
    lines = [ln["text"] for ln in r["lines"]]
    assert len(lines) > 3
    for ln in r["lines"]:
        assert ln["width"] <= 120 + 1e-6
    # Latin words never split; Chinese characters may.
    for a, b in zip(lines, lines[1:]):
        assert not (a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum()), (a, b)
    assert any(not a[-1].isascii() and not b[0].isascii() for a, b in zip(lines, lines[1:]))
    assert not r["overflow"]


def test_korean_breaks_and_measures():
    text = "서울에서 열리는 봄 축제에 여러분을 초대합니다. 음악과 음식, 그리고 불꽃놀이가 기다립니다."
    r = dd.text_layout(text, width=150, font_size=14)
    assert len(r["lines"]) >= 3
    assert all(ln["width"] <= 150 + 1e-6 for ln in r["lines"])
    assert {g["font"] for g in r["glyphs"] if g["text"].strip() and not g["text"].isascii()} == {"Noto Sans CJK KR"}


# ---------------------------------------------------------------------------
# Measuring, fitting and flowing


def test_metrics_are_square_ems():
    c = dd.Canvas(400, 100)
    c.text_size(20)
    assert c.text_width("一二三四五") == pytest.approx(100.0, rel=1e-3)
    b = c.text_bounds("一二三四五", 10, 50)
    assert b["w"] == pytest.approx(100.0, rel=1e-3)
    r = dd.text_layout("春", font_size=100)
    x0, y0, w, h = r["ink"]
    # A Chinese character fills most of its em box.
    assert 70 < w <= 100 and 70 < h <= 100


def test_fit_box_and_width_with_cjk():
    r = dd.text_layout("新年快乐，万事如意，恭喜发财", width=200, height=90, fit="box", font_size=500)
    assert not r["overflow"]
    assert r["font_size"] > 20
    assert all(ln["width"] <= 200 + 1e-6 for ln in r["lines"])
    assert r["bounds"][3] <= 90 + 1e-6
    r = dd.text_layout("新年快乐", width=300, fit="width", font_size=10)
    assert r["lines"][0]["width"] == pytest.approx(300, rel=1e-3)
    assert r["font_size"] == pytest.approx(75, rel=1e-3)


def test_flows_inside_a_circle():
    circle = [(100 + 90 * math.cos(t), 100 + 90 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 96)]
    r = dd.text_layout(JA, inside=circle, font_size=11, align="center", fit="box")
    assert not r["overflow"]
    assert len(r["lines"]) > 5
    for g in r["glyphs"]:
        cx = g["x"] + 0.5 * g["advance"]
        assert math.hypot(cx - 100, g["y"] - 100) < 92


# ---------------------------------------------------------------------------
# Lazy loading and the missing package


@pytest.fixture
def no_cjk_package(monkeypatch):
    loaded = set(text_family._CJK_LOADED)
    state = dict(text_family._CJK_STATE)
    text_family._CJK_LOADED.clear()
    text_family._CJK_STATE.update(missing=False, warned=False)
    monkeypatch.setattr(text_family, "_cjk_font_files", lambda: None)
    yield
    text_family._CJK_LOADED.clear()
    text_family._CJK_LOADED.update(loaded)
    text_family._CJK_STATE.clear()
    text_family._CJK_STATE.update(state)


def test_missing_package_warns_in_facts(no_cjk_package):
    @dd.program(size=(200, 100))
    def card(p):
        p.background(255)
        p.fill(0)
        p.text("新年快乐", 10, 50, font_size=24)
        p.text("新年快乐", 10, 90, font_size=24)

    img = dd.render(card, width=200)
    warns = [w for w in img.facts["warnings"] if "doodla-fonts-cjk" in w]
    assert len(warns) == 1
    assert "pip install doodla-fonts-cjk" in warns[0]
    # A second render warns again.
    img = dd.render(card, width=200)
    assert any("doodla-fonts-cjk" in w for w in img.facts["warnings"])


def test_missing_package_warns_outside_a_render(no_cjk_package):
    c = dd.Canvas(100, 50)
    with pytest.warns(UserWarning, match="doodla-fonts-cjk"):
        c.text("こんにちは", 0, 30)


def test_no_warning_and_nothing_missing_with_the_package():
    @dd.program(size=(300, 100))
    def card(p):
        p.background(255)
        p.fill(0)
        p.text("新年快乐 こんにちは 안녕하세요", 10, 50, font_size=16)

    img = dd.render(card, width=300)
    assert not any("doodla-fonts-cjk" in w for w in img.facts["warnings"])
    r = dd.text_layout("新年快乐 こんにちは 안녕하세요")
    assert not any(g["missing"] for g in r["glyphs"])


def test_latin_only_programs_do_not_load_cjk(monkeypatch):
    calls = []
    monkeypatch.setattr(text_family, "_cjk_font_files", lambda: calls.append(1))
    loaded = set(text_family._CJK_LOADED)
    text_family._CJK_LOADED.clear()
    try:
        dd.text_layout("Plain Latin text, café, naïve — no CJK here.")
        assert not calls
    finally:
        text_family._CJK_LOADED.update(loaded)


def test_ragged_cjk_lines_fill_the_measure():
    width = 12 * 15
    r = dd.text_layout(JA, width=width, font_size=12)
    for ln in r["lines"][:-1]:
        # Short of the measure by at most a character and a kinsoku pull-back.
        assert ln["width"] >= width - 2 * 12 - 1e-6, ln
    assert sum(ln["width"] >= width - 12 - 1e-6 for ln in r["lines"][:-1]) >= len(r["lines"]) // 2
