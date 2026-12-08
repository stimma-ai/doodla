"""Showcase for Chinese, Japanese and Korean text: a Lunar New Year card, a Japanese
menu, a Korean poster, mixed Latin and CJK paragraphs, regional glyph forms side by
side, weights, line breaking and flow. Needs the doodla-fonts-cjk package."""

import math

import numpy as np
from _common import dd, grid

TITLE = "cjk: Chinese, Japanese and Korean text (doodla-fonts-cjk)"

W = 640
INK = "#1d1b22"
MUTED = "#7a7480"
PAPER = "#f7f4ec"


def card(bg: str = PAPER) -> dd.Canvas:
    c = dd.Canvas(W, W, density=1, background=bg)
    c.no_stroke()
    return c


def _poly_circle(cx, cy, r, n=180):
    return [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


# ---------------------------------------------------------------------------
# Designed pieces


def lunar_new_year():
    """A red card with gold foil: a diamond with the character for fortune, the
    greeting in serif, and wishes below."""
    c = card("#a5141c")
    c.paper(stock="cardstock", color="#a5141c", seed=3)
    gold = dd.Canvas(W, W, density=1)
    gold.no_stroke()
    gold.fill(255)
    # A diamond frame with a thin inner rule.
    cx, cy, r = 320, 210, 150
    gold.begin_shape()
    for k in range(4):
        a = k * math.pi / 2
        gold.vertex(cx + r * math.cos(a), cy + r * math.sin(a))
    gold.begin_contour()
    for k in range(4):
        a = -k * math.pi / 2
        gold.vertex(cx + (r - 8) * math.cos(a), cy + (r - 8) * math.sin(a))
    gold.end_contour()
    gold.end_shape("close")
    gold.text("福", cx, cy + 62, font_size=170, font="serif", weight=800, align="center", fill="white")
    gold.text("新年快乐", 320, 470, font_size=84, font="serif", weight=800, align="center", fill="white")
    gold.text("恭喜发财 · 万事如意 · 岁岁平安", 320, 530, font_size=26, font="serif", weight=500, align="center",
              tracking=80, fill="white")
    gold.text("二〇二六 丙午马年", 320, 590, font_size=20, font="serif", weight=600, align="center", tracking=300,
              fill="white")
    c.foil(gold, metal="gold", seed=5)
    return c


def japanese_menu():
    """A menu card in Mincho (serif) with dot leaders and a red seal."""
    c = card("#f4ede0")
    c.paper(stock="washi", color="#f4ede0", seed=2)
    c.fill(INK)
    c.text_font("serif", lang="ja")
    c.text("お品書き", 320, 96, font_size=56, weight=700, align="center", tracking=200)
    c.fill("#8a2b1f")
    c.text("季節の料理と地酒", 320, 136, font_size=18, weight=500, align="center", tracking=300)
    c.fill("#8a2b1f")
    c.rect(150, 160, 340, 1.2)
    items = [
        ("先付", "胡麻豆腐　山葵添え", "¥600"),
        ("お造り", "本日の鮮魚三種盛り", "¥1,800"),
        ("焼物", "鰆の西京焼き", "¥1,200"),
        ("揚物", "海老と季節野菜の天ぷら", "¥1,500"),
        ("煮物", "筍と若布の炊き合わせ", "¥900"),
        ("食事", "鯛めし（土鍋炊き）", "¥1,600"),
        ("甘味", "抹茶のわらび餅", "¥500"),
    ]
    y = 214
    for kind, dish, price in items:
        c.fill("#8a2b1f")
        c.text(kind, 70, y, font_size=17, weight=700)
        c.fill(INK)
        c.text(dish, 150, y, font_size=22, weight=500)
        w = c.text_width(dish, font_size=22, weight=500)
        pw = c.text_width(price, font_size=20, weight=600)
        x0, x1 = 150 + w + 12, 570 - pw - 12
        c.fill("#9b9188")
        x = x0
        while x < x1:
            c.circle(x, y - 6, 2.2)
            x += 9
        c.fill(INK)
        c.text(price, 570, y, font_size=20, weight=600, align="right")
        y += 52
    c.fill("#6b625a")
    c.text("※ 価格はすべて税込です。食材の都合により内容が変わることがございます。", 70, 590, 420, font_size=13)
    # A seal in the corner.
    c.fill("#b3261e")
    c.rect(512, 548, 64, 64, 6)
    c.fill("#f4ede0")
    c.text("旬", 544, 598, font_size=46, weight=800, align="center")
    return c


def korean_poster():
    """A festival poster: heavy Hangul display lines, details in lighter weights."""
    c = card("#16213e")
    c.fill("#e94560")
    c.circle(560, 120, 300)
    c.fill("#f5a623")
    c.circle(610, 640, 220)
    c.fill("#f8f5f0")
    c.text_font("sans", lang="ko")
    c.text("서울", 34, 40, font_size=150, weight=900, valign="top", tracking=-40)
    c.text("봄 축제", 34, 205, font_size=128, weight=900, valign="top", tracking=-40)
    c.fill("#f5a623")
    c.rect(40, 392, 300, 6)
    c.fill("#f8f5f0")
    c.text("2026. 4. 18 – 4. 20", 40, 446, font_size=30, weight=700)
    c.text("한강공원 · 무료 입장", 40, 486, font_size=22, weight=500)
    c.fill("#c8cbe0")
    c.text("음악과 음식, 그리고 밤하늘을 수놓는 불꽃놀이가 여러분을 기다립니다. 가족, 친구와 함께 "
           "봄밤의 강변을 걸어 보세요.", 40, 512, 420, font_size=17, weight=400, leading=27)
    return c


def mixed_paragraphs():
    """Latin and CJK in the same lines: words stay whole, Chinese characters break
    anywhere the rules allow, justification opens the gaps between characters."""
    c = card()
    c.fill(INK)
    c.text("Mixed Latin and CJK", 40, 58, font_size=28, weight=700)
    c.fill(MUTED)
    c.text("left: justified Chinese with English words · right: Japanese, ragged, kinsoku", 40, 82, font_size=12.5)
    zh = ("doodla 是一个为 agent 设计的绘图库：用 Python 写 p5 风格的 program，就能得到 print-ready 的图片。"
          "它支持纸张、油墨、烫金等真实材质，也会报告画面的 facts，比如文字的对比度和边界。"
          "中文、日文和韩文的字体来自 Noto CJK，按需加载。")
    ja = ("このライブラリは、Python で書いたプログラムから印刷品質の画像を作ります。"
          "「紙」「インク」「箔押し」などの素材を再現し、描いた内容について facts（事実）を返します。"
          "行頭に句読点や閉じ括弧が来ないよう、禁則処理を行います。")
    for x, text, kw in ((40, zh, dict(align="justify", font="serif")), (340, ja, dict(lang="ja"))):
        c.stroke("#c9c2b6")
        c.stroke_weight(1)
        c.no_fill()
        c.rect(x - 10, 106, 280, 420)
        c.no_stroke()
        c.fill(INK)
        c.text(text, x, 118, 260, 400, font_size=20.5, leading=33, **kw)
    c.fill(INK)
    c.text("Korean: 한국어 문장 안의 English words와 숫자 2026도 자연스럽게.", 40, 560, 560, font_size=18)
    c.text("Bopomofo ㄅㄆㄇㄈ · 全角！？ · Ｆｕｌｌｗｉｄｔｈ ＡＢＣ　１２３", 40, 600, font_size=18)
    return c


REGION_CHARS = "骨直令冷次化返誤"
REGIONS = [("SC", "zh-Hans"), ("TC", "zh-Hant"), ("HK", "zh-HK"), ("JP", "ja"), ("KR", "ko")]


def regional_forms():
    """The same code points in each region's standard: lang= picks them."""
    c = card("#fbfaf7")
    c.fill(INK)
    c.text("One code point, five regional forms", 30, 50, font_size=26, weight=700)
    c.fill(MUTED)
    c.text("lang= 'zh-Hans', 'zh-Hant', 'zh-HK', 'ja', 'ko' on the same characters", 30, 74, font_size=12.5)
    top = 96
    for block, font in enumerate(("sans", "serif")):
        y0 = top + block * 272
        c.fill(MUTED)
        c.text(font, 30, y0 + 18, font_size=13, weight=600)
        for row, (code, lang) in enumerate(REGIONS):
            y = y0 + 40 + row * 46
            if row % 2 == 0:
                c.fill("#efebe3")
                c.rect(24, y - 34, 592, 46)
            c.fill(MUTED)
            c.text(code, 34, y, font_size=16, weight=700)
            c.fill(INK)
            for k, ch in enumerate(REGION_CHARS):
                c.text(ch, 100 + k * 64, y + 2, font_size=38, font=font, lang=lang)
    return c


def weights():
    """The variable weight axis from 100 to 900, sans and serif."""
    c = card()
    c.fill(INK)
    c.text("Weights 100 to 900", 30, 50, font_size=26, weight=700)
    c.fill(MUTED)
    c.text("variable CJK faces: any weight=; serif stops at 200", 30, 74, font_size=12.5)
    ws = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    for k, w in enumerate(ws):
        x = 40 + k * 64
        c.fill(MUTED)
        c.text(str(w), x + 24, 112, font_size=11, align="center")
        c.fill(INK)
        c.text("永", x, 180, font_size=52, weight=w)
        c.text("永", x, 260, font_size=52, weight=w, font="serif")
        c.text("한", x, 340, font_size=52, weight=w, lang="ko")
        c.text("あ", x, 420, font_size=52, weight=w, font="serif")
    c.fill(INK)
    c.text("春眠不觉晓，处处闻啼鸟。", 40, 500, font_size=34, weight=250, font="serif")
    c.text("夜来风雨声，花落知多少。", 40, 560, font_size=34, weight=850)
    return c


def flow_and_fit():
    """Text flowing inside a circle, fit to boxes, and a narrow column where the
    line-start and line-end rules decide every break."""
    c = card()
    c.fill(INK)
    c.text("Flow, fit and kinsoku", 30, 50, font_size=26, weight=700)
    c.fill(MUTED)
    c.text("inside= a circle; fit='box'; a 9-em column with closing marks", 30, 74, font_size=12.5)
    circ = _poly_circle(190, 300, 160)
    c.fill("#e6eef5")
    c.begin_shape()
    for x, y in circ:
        c.vertex(x, y)
    c.end_shape("close")
    c.fill("#23395d")
    ja = ("吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。何でも薄暗いじめじめした所で"
          "ニャーニャー泣いていた事だけは記憶している。吾輩はここで始めて人間というものを見た。")
    c.text(ja, font_size=40, inside=circ, fit="box", align="center", valign="center", font="serif")
    boxes = [(380, 110, 230, 90, "新年快乐"), (380, 214, 230, 150, "恭喜发财，万事如意，身体健康")]
    for x, y, w, h, t in boxes:
        c.stroke("#c9c2b6")
        c.no_fill()
        c.rect(x, y, w, h)
        c.no_stroke()
        c.fill("#a5141c")
        c.text(t, x + 6, y + 6, w - 12, h - 12, font_size=300, fit="box", align="center", valign="center",
               weight=800, font="serif")
    col = "「わかりました。」と彼は言った。（でも、本当は――）ちょっと待って！ええ、そうです。"
    cw = 9 * 18
    c.fill("#efebe3")
    c.rect(392, 392, cw + 16, 150)
    c.fill(INK)
    c.text(col, 400, 400, cw, 140, font_size=18, leading=27)
    c.fill(MUTED)
    c.text("no line starts with 。」）！、", 392, 570, font_size=12)
    c.text("no line ends with 「（", 392, 588, font_size=12)
    return c


def seal_and_ring():
    """CJK on a circle: a round seal with the greeting around its rim."""
    c = card("#f4ede0")
    c.paper(stock="washi", color="#f4ede0", seed=9)
    red = dd.Canvas(W, W, density=1)
    red.no_fill()
    red.stroke(255)
    red.stroke_weight(10)
    red.circle(320, 300, 440)
    red.stroke_weight(3)
    red.circle(320, 300, 300)
    red.no_stroke()
    red.fill(255)
    red.text_on_circle("恭贺新禧 · 吉祥如意 · 阖家幸福 · 万事顺遂 · ", (320, 300), 182, font_size=34, font="serif",
                       weight=700, stretch=True)
    red.text("春", 320, 362, font_size=170, font="serif", weight=900, align="center")
    c.foil(red, metal="copper", color="#b3261e", finish="matte", seed=4)
    c.fill(INK)
    c.text("text_on_circle with Chinese, foil in red", 320, 600, font_size=14, align="center", fill="#6b625a")
    return c


def sheet():
    cells = [
        ("Lunar New Year card: serif CJK in gold foil", lunar_new_year()),
        ("Japanese menu: Mincho, leaders, seal", japanese_menu()),
        ("Korean poster: heavy Hangul display type", korean_poster()),
        ("Mixed Latin and CJK paragraphs", mixed_paragraphs()),
        ("Regional forms: SC, TC, HK, JP, KR", regional_forms()),
        ("Weights 100 to 900", weights()),
        ("Flow inside a shape, fit, kinsoku", flow_and_fit()),
        ("Chinese on a circle: a seal", seal_and_ring()),
    ]
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=4, cell=W, title=TITLE,
                notes="Fonts: Noto Sans CJK and Noto Serif CJK from the optional doodla-fonts-cjk package, loaded "
                      "on first use.")
