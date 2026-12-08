"""Showcase for type: the bundled fonts, layout, OpenType features, type on paths,
type as shape and field, and small sizes at print density."""

import math
from pathlib import Path

import numpy as np
from _common import dd, grid

TITLE = "text: fonts, shaping, layout, type on paths, type as field"

W = 640
PAPER = "#f7f4ec"
INK = "#1d1b22"
MUTED = "#7a7480"
GOLD = "#a8822f"

WORDS = (
    "Typography is the craft of endowing human language with a durable visual form. A well set page "
    "invites the eye to rest: even color across the measure, generous margins, quiet word spaces, and "
    "lines that neither crowd nor drift apart. Justified text asks more of the setter, since every line "
    "must end flush, and the space between words is stretched to make it so. "
)


def card(bg: str = PAPER) -> dd.Layer:
    return dd.Layer(W, W, density=1, background=bg)


def _rgba(color) -> np.ndarray:
    c = dd.Layer(1, 1, background=color).numpy()[0, 0]
    return c.astype(np.float32)


def paint(layer: dd.Layer, cov: np.ndarray, color) -> dd.Layer:
    """Paints `color` through a coverage array (h, w) onto an opaque layer."""
    a = layer.numpy()
    c = _rgba(color)
    k = np.clip(cov, 0, 1)[..., None] * c[3]
    a[..., :3] = a[..., :3] * (1 - k) + c[:3] * k
    return dd.Layer.from_numpy(a, density=layer.density)


def hline(layer, x0, x1, y, w=1.0, color=INK):
    h, wd = layer.height, layer.width
    d = layer.density
    yy = (np.arange(h) + 0.5)[:, None] / d
    xx = (np.arange(wd) + 0.5)[None, :] / d
    cov = np.clip(w / 2 - np.abs(yy - y) + 0.5 / d, 0, 1 / d) * d
    cov = cov * ((xx >= x0) & (xx <= x1))
    return paint(layer, cov, color)


def ring(layer, cx, cy, r, w=1.0, color=INK):
    d = layer.density
    yy, xx = np.mgrid[0:layer.height, 0:layer.width]
    dist = np.hypot((xx + 0.5) / d - cx, (yy + 0.5) / d - cy)
    cov = np.clip((w / 2 - np.abs(dist - r)) * d + 0.5, 0, 1)
    return paint(layer, cov, color)


def frame(layer, x, y, w, h, color="#c9c2b6"):
    for yy in (y, y + h):
        layer = hline(layer, x, x + w, yy, 1, color)
    a = layer.numpy()
    c = _rgba(color)[:3]
    a[int(y):int(y + h), int(x)] = np.r_[c, 1]
    a[int(y):int(y + h), int(x + w)] = np.r_[c, 1]
    return dd.Layer.from_numpy(a)


# ---------------------------------------------------------------------------
# Specimens


def fitted(size: float, text: str, width: float, **kw) -> float:
    """`size`, or smaller so one line of `text` fits `width`."""
    lines = dd.text_layout(text, font_size=size, wrap="none", glyphs=False, **kw)["lines"]
    w = max(ln["width"] for ln in lines)
    return min(size, size * width / w) if w > 0 else size


def specimen(family: str, role: str, note: str, sample: str, size: float = 64, italic: bool = True,
             features: str = "", weights: bool = True) -> dd.Layer:
    L = card()
    f = dict(font=family, features=features)
    L.text(family, 40, 92, font_size=fitted(size, family, 560, **f), fill=INK, **f)
    L.text(f"{role}  ·  {note}", 42, 136, font_size=13, font="Inter", weight=500, fill=MUTED, tracking=40)
    L = hline(L, 40, 600, 154, 1, "#d8d1c4")
    y = 196
    for line in ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "0123456789 &?!@#%(€$£)"):
        L.text(line, 40, y, font_size=fitted(26, line, 560, **f), fill=INK, **f)
        y += 38
    y += 40
    for s_ in (40, 24, 15, 10):
        L.text(sample, 40, y, font_size=fitted(s_, sample, 560, **f), fill=INK, **f)
        y += s_ * 1.3 + 12
    if italic:
        L.text(sample, 40, y + 22, font_size=fitted(24, sample, 560, style="italic", **f), style="italic", fill=INK, **f)
    if weights:
        for x, (name, w) in zip((40, 180, 320, 460), (("Light", 300), ("Regular", 400), ("Bold", 700),
                                                         ("Black", 900))):
            L.text(name, x, 600, font_size=18, weight=w, fill=MUTED, **f)
    return L


def specimens():
    return [
        ("Inter: sans, the default", specimen("Inter", "Sans", "variable wght 100–900, opsz 14–32",
                                              "Quick wafting zephyrs vex bold Jim")),
        ("EB Garamond: text serif", specimen("EB Garamond", "Text serif", "small caps, oldstyle figures, swashes",
                                             "Sphinx of black quartz, judge my vow")),
        ("Playfair Display: display serif", specimen("Playfair Display", "Display serif", "high contrast, wght 400–900",
                                                     "Jackdaws love my big sphinx")),
        ("Great Vibes: calligraphic script", specimen("Great Vibes", "Script", "contextual forms, ligatures",
                                                      "Pack my box with five dozen jugs", size=72, italic=False,
                                                      weights=False)),
        ("JetBrains Mono: monospace", specimen("JetBrains Mono", "Monospace", "wght 100–800, slashed zero",
                                               "fn main() { let x = 0x1F; }", size=50, features="zero")),
    ]


# ---------------------------------------------------------------------------
# Layout


def variable_axes():
    L = card()
    L.text("Variable weight", 40, 64, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("one Inter file, any weight from 100 to 900", 40, 92, font_size=14, font="Inter", fill=MUTED)
    y = 150
    for w in range(100, 1000, 100):
        L.text("Hamburgefonstiv", 40, y, font_size=40, font="Inter", weight=w, fill=INK)
        L.text(str(w), 560, y, font_size=14, font="JetBrains Mono", fill=MUTED, align="right")
        y += 52
    return L


def justified():
    L = card()
    L.text("On the Page", 60, 68, font_size=34, font="EB Garamond", weight=500, fill=INK)
    L.text("justified optimal-fit breaking and hyphenation, EB Garamond, oldstyle figures", 60, 94, font_size=13.5,
           font="EB Garamond", style="italic", fill=MUTED)
    L = hline(L, 60, 580, 114, 0.8, "#cfc6b8")
    body = WORDS + "In 1923 the shop set 2,450 pages by hand."
    L.text(body, 60, 132, 520, 145, font_size=16.5, font="EB Garamond", leading=23, align="justify", features="onum")
    lay = dd.text_layout(body, 60, 132, 520, 145, font_size=16.5, font="EB Garamond", leading=23, align="justify",
                         features="onum", glyphs=False)
    for x in (60, 580):
        L = paint(L, _vline_cov(L, x, 126, lay["bounds"][1] + lay["bounds"][3] + 2), "#d06a4e")
    y_col = 294
    L = hline(L, 60, 580, y_col - 16, 0.6, "#ded7ca")
    col1 = (
        "In a narrow column the eye notices every river of white space. Without hyphenation, long words "
        "like typography, proportion, or architecture leave gaping holes on the line above them. Pattern "
        "hyphenation and optimal-fit breaking distribute the slack across the entire paragraph."
    )
    col2 = (
        "Even color comes from restraint: subtle word-space shrinking where a line nearly fits, avoiding "
        "consecutive hyphenated endings, and keeping punctuation balanced against the margins. The result "
        "reads quietly at any measure, from a wide folio to a pocket two-column edition."
    )
    for cx, txt in ((60, col1), (336, col2)):
        L.text(txt, cx, y_col, 244, 300, font_size=15.5, font="EB Garamond", leading=21.5, align="justify",
               features="onum")
        cl = dd.text_layout(txt, cx, y_col, 244, 300, font_size=15.5, font="EB Garamond", leading=21.5, align="justify",
                            features="onum", glyphs=False)
        for x in (cx, cx + 244):
            L = paint(L, _vline_cov(L, x, y_col - 4, cl["bounds"][1] + cl["bounds"][3] + 2), "#d06a4e")
    return L


def _vline_cov(L, x, y0, y1, w=0.6):
    xx = (np.arange(L.width) + 0.5)[None, :]
    yy = (np.arange(L.height) + 0.5)[:, None]
    return np.clip(w / 2 - np.abs(xx - x) + 0.5, 0, 1) * ((yy >= y0) & (yy <= y1))


def features():
    L = card()
    L.text("OpenType features", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("off", 230, 100, font_size=13, font="Inter", weight=600, fill=MUTED, tracking=80)
    L.text("on", 440, 100, font_size=13, font="Inter", weight=600, fill=MUTED, tracking=80)
    rows = [
        ("small_caps", "Small Capitals", "EB Garamond", "normal", "smcp"),
        ("oldstyle", "1984 · 2025", "EB Garamond", "normal", "onum"),
        ("fractions", "1/2  3/4  7/8", "EB Garamond", "normal", "frac"),
        ("swash", "Queen Anne", "EB Garamond", "italic", "swsh"),
        ("dlig", "Strict fact", "EB Garamond", "normal", "dlig hlig"),
        ("no_ligatures", "office fluff", "EB Garamond", "normal", "-liga"),
        ("ss01 cv11", "a 1469 t", "Inter", "normal", "ss01 cv11"),
        ("tabular", "1111|8888", "Inter", "normal", "tnum"),
        ("case", "(HE-LLO)", "Inter", "normal", "case"),
        ("zero", "0O 1010", "JetBrains Mono", "normal", "zero"),
    ]
    y = 150
    for label, sample, font, style, feat in rows:
        L.text(label, 40, y, font_size=12, font="JetBrains Mono", fill=MUTED)
        L.text(sample, 230, y, font_size=26, font=font, style=style, fill=INK)
        L.text(sample, 440, y, font_size=26, font=font, style=style, features=feat, fill="#8a2b1c")
        L = hline(L, 40, 600, y + 14, 0.5, "#e2dccf")
        y += 47
    return L


def complex_scripts():
    L = card()
    L.text("Scripts and directions", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("shaping with fallback fonts; right to left by the bidi algorithm", 40, 86, font_size=13, font="Inter",
           fill=MUTED)
    L.text("مرحبا بالعالم", 600, 160, font_size=44, align="right", fill=INK)
    L.text("שלום עולם", 600, 230, font_size=40, align="right", fill=INK)
    L.text("नमस्ते दुनिया", 40, 230, font_size=36, fill=INK)
    L.text("Καλημέρα κόσμε · Привет, мир", 40, 290, font_size=28, fill=INK)
    L.text("Tiếng Việt có dấu · Ærøskøbing · Łódź", 40, 336, font_size=26, font="EB Garamond", fill=INK)
    L.text("The price is 120 ש״ח (about 32 €) today.", 40, 386, font_size=22, fill=INK)
    para = ("اللغة العربية من أكثر اللغات انتشارا في العالم، وتكتب من اليمين إلى اليسار بحروف متصلة "
            "تتغير أشكالها بحسب موقعها في الكلمة.")
    L.text(para, 40, 420, 560, font_size=24, leading=40, align="right", direction="rtl", fill=INK)
    return L


def fit_boxes():
    L = card()
    L.text("Fit to a box", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("fit='box' picks the largest size that wraps into each frame", 40, 86, font_size=13, font="Inter",
           fill=MUTED)
    boxes = [(40, 120, 560, 120), (40, 270, 260, 330), (330, 270, 270, 150), (330, 450, 270, 150)]
    msg = "Set this sentence as large as the frame allows"
    for i, (x, y, w, h) in enumerate(boxes):
        L = frame(L, x, y, w, h)
        font = ["Playfair Display", "Inter", "EB Garamond", "JetBrains Mono"][i]
        L.text(msg, x + 8, y + 8, w - 16, h - 16, font_size=200, font=font, fit="box", align="center",
               valign="center", weight=700 if i == 1 else 400, fill=INK)
    return L


# ---------------------------------------------------------------------------
# Designed pieces


def wedding():
    L = card("#fbf8f1")
    L.text("together with their families", 320, 120, font_size=15, font="EB Garamond", features="all_small_caps",
           tracking=180, align="center", fill=MUTED)
    L.text("Ada", 300, 245, font_size=104, font="Great Vibes", align="right", fill=INK)
    L.text("&", 320, 290, font_size=70, font="Playfair Display", style="italic", align="center", fill=GOLD)
    L.text("Lin", 330, 345, font_size=104, font="Great Vibes", align="left", fill=INK)
    L.text("request the pleasure of your company", 320, 410, font_size=20, font="EB Garamond", style="italic",
           align="center", fill=INK)
    L = hline(L, 250, 390, 438, 0.8, GOLD)
    L.text("Saturday, the fourteenth of June 2025", 320, 476, font_size=18, font="EB Garamond",
           features="onum", align="center", fill=INK)
    L.text("at four o’clock in the afternoon", 320, 502, font_size=18, font="EB Garamond", align="center", fill=INK)
    L.text("Villa Aurora · Fiesole · Florence", 320, 560, font_size=14, font="EB Garamond",
           features="all_small_caps", tracking=160, align="center", fill=MUTED)
    return L


def poster():
    L = card("#14213d")
    L.text("NIGHT", 36, 36, 568, font_size=100, font="Inter", weight=900, fit="width", tracking=-25,
           valign="top", fill=None, stroke="#fca311", stroke_weight=2.5)
    L.text("NIGHT", 36, 214, 568, font_size=100, font="Inter", weight=900, fit="width", tracking=-25,
           valign="top", fill="#fca311")
    L.text("MARKET", 36, 392, 568, font_size=100, font="Inter", weight=900, fit="width", tracking=-25,
           valign="top", fill="#e5e5e5", stroke="#fca311", stroke_weight=6, stroke_behind=True)
    L.text("FRIDAYS · 8 PM TILL LATE · PIER 9", 320, 604, font_size=18, font="Inter", weight=600, tracking=260,
           align="center", fill="#fca311")
    return L


def label():
    L = card("#efe7d6")
    L = frame(L, 70, 70, 500, 500, "#7b2d26")
    L = frame(L, 80, 80, 480, 480, "#7b2d26")
    L.text("Domaine des Collines", 320, 210, font_size=46, font="Playfair Display", style="italic",
           align="center", fill="#7b2d26")
    L = hline(L, 200, 440, 250, 0.8, "#7b2d26")
    L.text("Grand Réserve", 320, 300, font_size=26, font="EB Garamond", features="all_small_caps", tracking=320,
           align="center", fill=INK)
    L.text("Pinot Noir", 320, 350, font_size=22, font="EB Garamond", features="small_caps", tracking=120,
           align="center", fill=INK)
    L.text("Vallée de la Loire · 2019", 320, 390, font_size=20, font="EB Garamond", features="small_caps onum",
           tracking=100, align="center", fill=INK)
    L = hline(L, 260, 380, 430, 0.8, "#7b2d26")
    L.text("mis en bouteille au domaine", 320, 490, font_size=15, font="EB Garamond", style="italic",
           align="center", fill=MUTED)
    return L


def badge():
    L = card("#f4efe4")
    cx = cy = 320
    for r, w in ((290, 3), (282, 1), (190, 1), (182, 3)):
        L = ring(L, cx, cy, r, w, "#23395d")
    L.text_on_circle("HANDSET IN THE STUDIO", (cx, cy), 214, font_size=36, font="Inter", weight=800, tracking=160,
                     fill="#23395d")
    L.text_on_circle("EST. MMXXV · DOODLA TYPE", (cx, cy), 252, angle="90deg", direction="counterclockwise",
                     font_size=30, font="Inter", weight=600, tracking=180, fill="#23395d")
    L.text("D", cx, cy, font_size=210, font="Playfair Display", weight=900, align="center", valign="center",
           fill="#b5452b")
    return L


def wavy():
    L = card()
    L.text("Type on a path", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("rigid letters above; bent letters (warp=True) below", 40, 86, font_size=13, font="Inter", fill=MUTED)
    xs = np.linspace(20, 620, 400)
    for k, (y0, warp, font, size) in enumerate(((240, False, "EB Garamond", 40), (450, True, "Playfair Display", 56))):
        pts = [(float(x), y0 + 55 * math.sin((x - 20) / 95.0)) for x in xs]
        cov = np.zeros((L.height, L.width), np.float32)
        for x, y in pts[::6]:
            ix, iy = int(x), int(y)
            cov[iy - 1:iy + 2, ix - 1:ix + 2] = 0.6
        L = paint(L, cov, "#d06a4e")
        L.text_on_path("along a wave the letters follow the curve" if not warp else "bending letters flow",
                       pts, font_size=size, font=font, align="center", warp=warp, fill=INK,
                       style="italic" if warp else "normal", shift=6)
    return L


def distance_field():
    like = card()
    sd = dd.text_field("Ag", 60, 470, font_size=420, font="Playfair Display", weight=900, like=like,
                       kind="distance").numpy()
    band = 6.0
    t = np.clip(-sd / 60, 0, 1)
    u = np.clip(sd / 120, 0, 1)
    inside = np.stack([0.98 - 0.25 * t, 0.62 - 0.4 * t, 0.30 - 0.2 * t], -1)
    outside = np.stack([0.93 - 0.6 * u, 0.95 - 0.45 * u, 0.98 - 0.25 * u], -1)
    rgb = np.where((sd < 0)[..., None], inside, outside)
    m = np.abs(sd - band * np.round(sd / band))
    lines = np.clip(1.0 - m / 0.7, 0, 1)
    rgb = rgb * (1 - 0.35 * lines[..., None])
    edge = np.clip(1.2 - np.abs(sd) * 1.2, 0, 1)
    rgb = rgb * (1 - edge[..., None]) + 0.1 * edge[..., None]
    a = np.concatenate([rgb, np.ones_like(sd)[..., None]], -1).astype(np.float32)
    L = dd.Layer.from_numpy(a)
    L.text("signed distance, isolines every 6 units", 40, 610, font_size=14, font="Inter", fill=INK)
    return L


def emboss():
    like = card()
    h = dd.text_field("Relief", 50, 200, 520, font_size=200, font="Playfair Display", weight=700, style="italic",
                      like=like, kind="bevel", spread=7, fit="width").numpy()
    h = np.sin(h * math.pi / 2) ** 0.7
    gy, gx = np.gradient(h * 9.0)
    n = np.stack([-gx, -gy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.array([-0.5, -0.6, 0.62])
    light /= np.linalg.norm(light)
    shade = np.clip(n @ light, 0, 1)
    flat = float(np.array([0, 0, 1.0]) @ light)
    base = np.array([0.93, 0.90, 0.84])
    rgb = base[None, None, :] * (0.78 + 0.32 * (shade / flat))[..., None]
    a = np.concatenate([np.clip(rgb, 0, 1), np.ones_like(h)[..., None]], -1).astype(np.float32)
    L = dd.Layer.from_numpy(a)
    L.text("text_field(kind='bevel') lit as a height", 40, 610, font_size=14, font="Inter", fill=MUTED)
    return L


def mask():
    like = card("#101014")
    cov = dd.text_field("BLOOM", 30, 70, 580, font_size=200, font="Playfair Display", weight=900, like=like,
                        fit="width", valign="top").numpy()
    yy, xx = np.mgrid[0:W, 0:W] / W
    n = dd.noise(scale=90, octaves=4, like=like).numpy()
    hue = 0.55 + 0.4 * xx + 0.3 * (n - 0.5)
    rgb = np.stack([0.5 + 0.5 * np.cos(6.283 * (hue + 0.0)), 0.5 + 0.5 * np.cos(6.283 * (hue + 0.33)),
                    0.5 + 0.5 * np.cos(6.283 * (hue + 0.67))], -1)
    bg = np.array([0.063, 0.063, 0.078])
    out = bg + (rgb - bg) * cov[..., None]
    L = dd.Layer.from_numpy(np.concatenate([out, np.ones((W, W, 1))], -1).astype(np.float32))
    L.text("text_field() as a mask over color and noise", 40, 330, font_size=15, font="Inter", fill="#9a98a6")
    cnv = dd.Canvas(W, W)
    cnv.text_size(150)
    cnv.text_font("Inter")
    cnv.text_weight(900)
    dots = cnv.text_to_points("points", 40, 590, spacing=5)
    cov = np.zeros((W, W), np.float32)
    for x, y in dots:
        cy_, cx_ = np.mgrid[-3:4, -3:4]
        disk = np.clip(2.2 - np.hypot(cx_ + (x % 1) - 0.5, cy_ + (y % 1) - 0.5), 0, 1)
        iy, ix = int(y), int(x)
        if 3 <= iy < W - 4 and 3 <= ix < W - 4:
            cov[iy - 3:iy + 4, ix - 3:ix + 4] = np.maximum(cov[iy - 3:iy + 4, ix - 3:ix + 4], disk)
    return paint(L, cov, "#f2c14e")


def strokes():
    L = card()
    L.text("Outline", 40, 130, font_size=96, font="Playfair Display", weight=900, fill=None, stroke=INK,
           stroke_weight=1.6)
    L.text("Inline", 40, 260, font_size=96, font="Inter", weight=900, fill="#2a6f97", stroke=PAPER, stroke_weight=1.8)
    L.text("Shadow", 46, 396, font_size=96, font="Inter", weight=900, fill="#d6cfc2")
    L.text("Shadow", 40, 390, font_size=96, font="Inter", weight=900, fill="#b5452b")
    L.text("Sticker", 40, 530, font_size=96, font="Great Vibes", fill="#1d1b22", stroke="white", stroke_weight=14,
           stroke_behind=True)
    return L


def canvas_paint():
    """Canvas text takes the canvas paint: gradients, strokes, transforms, blend."""
    p = dd.Canvas(W, W, background=PAPER)
    p.no_stroke()
    p.fill(INK)
    p.text("Canvas paint", 40, 60, font_size=30, font="Inter", weight=700)
    p.fill(MUTED)
    p.text("gradient fill, gradient stroke, rotation, multiply", 40, 86, font_size=13, font="Inter")
    p.fill(p.linear_gradient(40, 0, 600, 0, ["#e4572e", "#f3a712", "#29335c"]))
    p.text("SUNSET", 40, 230, font_size=150, font="Inter", weight=900, tracking=-20)
    p.no_fill()
    p.stroke(p.linear_gradient(0, 260, 0, 400, ["#29335c", "#a8822f"]))
    p.stroke_weight(2.5)
    p.text("Outline", 40, 390, font_size=130, font="Playfair Display", weight=900)
    p.push()
    p.translate(330, 560)
    p.rotate(-0.1)
    p.no_stroke()
    p.blend_mode("multiply")
    for i, c in enumerate(("#f3a712", "#4cb5ae", "#e4572e")):
        p.fill(c)
        p.text("overprint", 9 * i - 3, 8 * i - 8, font_size=96, font="EB Garamond", style="italic", weight=700,
               align="center")
    p.pop()
    return p


def synthetic():
    L = card()
    L.text("Synthetic bold and oblique", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("Great Vibes has one face; the rest is drawn from it", 40, 86, font_size=13, font="Inter", fill=MUTED)
    rows = (("regular", {}), ("bold (synthetic)", {"weight": 700}), ("oblique (synthetic)", {"style": "italic"}),
            ("bold oblique", {"weight": 800, "style": "italic"}))
    y = 190
    for label, kw in rows:
        L.text(label, 40, y - 62, font_size=12, font="JetBrains Mono", fill=MUTED)
        L.text("Evening Garden", 40, y, font_size=64, font="Great Vibes", fill=INK, **kw)
        y += 118
    return L


def multiline_paths():
    L = card()
    L.text("Lines along paths", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("each further line follows the parallel curve", 40, 86, font_size=13, font="Inter", fill=MUTED)
    xs = np.linspace(30, 610, 300)
    pts = [(float(x), 190 + 40 * math.sin((x - 30) / 90.0)) for x in xs]
    L.text_on_path("The river runs along its banks\nand the meadow follows it down\nto the sea at evening",
                   pts, font_size=22, leading=30, font="EB Garamond", align="center", fill=INK)
    L = ring(L, 320, 470, 150, 1.2, "#c9c2b6")
    L.text_on_circle("SEASIDE ROWING CLUB\nFOUNDED IN THE SPRING", (320, 470), 128, font_size=22, leading=30,
                     font="Inter", weight=700, tracking=120, fill="#23395d")
    L.text_on_circle("EST. MMXXV", (320, 470), 150, angle="90deg", direction="counterclockwise", font_size=18,
                     font="Inter", weight=600, tracking=200, shift=-18, fill="#23395d")
    L.text("1925", 320, 470, font_size=44, font="Playfair Display", weight=900, align="center", valign="center",
           fill="#b5452b")
    return L


def _poly_circle(cx, cy, r, n=180):
    return [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]


def _hexagon(cx, cy, r):
    return [(cx + r * math.cos(math.pi / 6 + k * math.pi / 3), cy + r * math.sin(math.pi / 6 + k * math.pi / 3))
            for k in range(6)]


def in_shapes():
    L = card()
    L.text("Text inside shapes", 40, 60, font_size=30, font="Inter", weight=700, fill=INK)
    L.text("each line as wide as the shape at its height", 40, 86, font_size=13, font="Inter", fill=MUTED)
    circ = _poly_circle(180, 330, 150)
    hexa = _hexagon(470, 330, 150)
    cov = np.zeros((W, W), np.float32)
    for shape_pts in (circ, hexa):
        n = len(shape_pts)
        for i in range(n):
            (x0, y0), (x1, y1) = shape_pts[i], shape_pts[(i + 1) % n]
            for t in np.linspace(0, 1, 60):
                x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                cov[int(y), int(x)] = 0.5
    L = paint(L, cov, "#d06a4e")
    words = WORDS.strip()
    L.text(words, font_size=12.5, font="EB Garamond", inside=circ, align="justify", valign="center", fill=INK)
    L.text(words, font_size=40, font="Inter", inside=hexa, fit="box", align="center", valign="center", fill="#23395d")
    tri = [(320, 500), (600, 620), (40, 620)]
    L.text("a pyramid of words widening toward its base, set with no hyphens", font_size=40, font="Playfair Display",
           inside=tri, fit="box", align="center", hyphenate="off", fill="#b5452b")
    return L


def tiny():
    """Small sizes at 300 dpi: document units are points (inch = 72)."""
    density = 300 / 72
    L = dd.Layer(W / density, W / density, density=density, background="white")
    y = 12.0
    for font in ("Inter", "EB Garamond", "Playfair Display"):
        for pt in (6, 7, 8, 9):
            L.text(f"{pt} pt  Hamburgefonstiv 0123", 8, y, font_size=pt, font=font, fill="black", _inch=72)
            y += pt * 1.3
        y += 5
    return L


def tiny_zoom(src: dd.Layer):
    from PIL import Image

    a = (np.clip(src.numpy()[..., :3], 0, 1) * 255).astype(np.uint8)
    crop = Image.fromarray(a).crop((28, 20, 188, 180))
    return crop.resize((W, W), Image.Resampling.NEAREST)


def sheet():
    cells = specimens()
    t = tiny()
    cells += [
        ("Variable axes: weight 100 to 900", variable_axes()),
        ("Justified paragraph, oldstyle figures", justified()),
        ("OpenType features off and on", features()),
        ("Complex scripts, right to left, fallback", complex_scripts()),
        ("Fit to a box", fit_boxes()),
        ("Wedding lockup", wedding()),
        ("Poster headline: fit to width", poster()),
        ("Small-caps label", label()),
        ("Text on a circle", badge()),
        ("Text on a wavy path", wavy()),
        ("Text as a signed distance field", distance_field()),
        ("Text as a height: bevel field", emboss()),
        ("Text as a mask; text to points", mask()),
        ("Outline, inline, shadow, sticker", strokes()),
        ("Canvas paint: gradients, rotation, multiply", canvas_paint()),
        ("Synthetic bold and oblique", synthetic()),
        ("Multi-line text on a path and a circle", multiline_paths()),
        ("Text flowing inside a circle, hexagon, triangle", in_shapes()),
        ("6 to 9 pt at 300 dpi, actual pixels", t),
        ("6 pt detail, 4x enlarged pixels", tiny_zoom(t)),
    ]
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=6, cell=W, title=TITLE,
                notes="Every cell is drawn by doodla text ops at its final pixel size; the cells are not resampled.")


_WORDS500 = " ".join((WORDS.split() * 20)[:500])


@dd.program(size=(1000, 1000))
def paragraph500(p, seed: int = 1):
    """A 500-word justified paragraph set with the p5 text verbs."""
    p.text_font("serif")
    p.text_size(14)
    p.text_align("justify")
    p.text(_WORDS500, 40, 40, 920)


@dd.program(size=(1000, 1000))
def headline_field(p, seed: int = 1):
    """A headline as a signed distance field on the canvas grid."""
    p.text_font("Playfair Display")
    p.text_weight(900)
    p.text_field("Doodla", 60, 700, font_size=300, kind="distance")


# Sweeps and op benchmarks share these arguments: readable on the standard input.
ARGS = {
    "text": {"text": WORDS, "x": 60, "y": 60, "width": 880, "font_size": 34, "font": "serif", "fill": "white"},
    "text_layout": {"text": _WORDS500, "x": 40, "y": 40, "width": 920, "font_size": 14},
    "text_paths": {"text": "Outline", "x": 60, "y": 600, "font_size": 240},
    "text_field": {"text": "Doodla", "x": 60, "y": 700, "font_size": 300, "kind": "distance"},
    "text_on_path": {"text": "along a curving path the letters ride", "font_size": 40, "fill": "white"},
    "text_on_circle": {"text": "AROUND THE WHOLE CIRCLE OF TYPE", "cx": 500, "cy": 500, "radius": 300, "font_size": 48,
                       "fill": "white", "weight": 700},
    "register_font": {"data": np.frombuffer(
        (Path(__file__).resolve().parents[1] / "assets/fonts/greatvibes/GreatVibes-Regular.ttf").read_bytes(), np.uint8)},
}
#: 1024 x 1024 targets: drawing and laying out a 500-word paragraph under 30 ms, a
#: distance field under 50 ms.
TARGETS = {"text": 30.0, "text_field": 50.0, "text_layout": 30.0, "text_on_path": 30.0, "text_on_circle": 30.0}
PROGRAMS = {"paragraph500": paragraph500, "headline_field": headline_field}
SKIP_SWEEP = ("register_font", "fonts", "font", "text_layout", "text_paths")
