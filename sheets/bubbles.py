"""Showcase for bubbles: speech and thought balloons, their bodies, tails and styles."""

import math

from _common import dd, grid

TITLE = "bubbles: speech and thought balloons (bodies, tails, styles)"

W = 512
PAPER = "#f7f3ea"
INK = "#1d1b22"
MUTED = "#8a8490"
SKIN = ["#f2c7a5", "#c98d64", "#8d5a3b", "#f6d9bf"]
SHIRT = ["#e76f51", "#2a9d8f", "#264653", "#e9c46a"]


def canvas(bg=PAPER, density=2.0):
    p = dd.Canvas(W, W, density=density)
    p.background(bg)
    return p


def head(p, x, y, r=34, i=0, look=0.0):
    """A small speaker: shoulders, a round head and two dot eyes; returns the mouth."""
    p.push()
    p.stroke(INK)
    p.stroke_weight(2.5)
    p.fill(SHIRT[i % 4])
    p.arc(x, y + r * 2.1, r * 2.6, r * 2.2, math.pi, 2 * math.pi, dd.CHORD)
    p.fill(SKIN[i % 4])
    p.circle(x, y, r * 2)
    p.no_stroke()
    p.fill(INK)
    p.circle(x - r * 0.35 + look * r * 0.2, y - r * 0.12, r * 0.18)
    p.circle(x + r * 0.35 + look * r * 0.2, y - r * 0.12, r * 0.18)
    p.pop()
    return (x + look * r * 0.3, y)


GAP = 48


def ink(p, weight=3.0):
    p.stroke(INK)
    p.stroke_weight(weight)
    p.stroke_join(dd.ROUND)
    p.fill(255)
    p.text_font("sans")
    p.text_weight(700)


def shape_cell(shape, words, size=30, w=330, h=210, **kw):
    p = canvas()
    to = head(p, 150, 430, i=len(shape) % 4)
    ink(p)
    p.text_size(size)
    p.bubble(270, 185, w, h, to=to, gap=GAP, shape=shape, text=words, **kw)
    return p


def bodies():
    return [
        shape_cell("rect", "A narrow escape, said the narrator.", 26),
        shape_cell("rounded", "Rounded corners, friendly and calm."),
        shape_cell("pill", "Short and snappy!", w=360, h=130),
        shape_cell("oval", "The classic oval balloon."),
        shape_cell("squircle", "Squircle: soft but square."),
        shape_cell("wobble", "Hand drawn, a bit loose.", seed=4),
        shape_cell("cloud", "Hmm... what if it rains?", seed=2, w=340, h=230),
        shape_cell("scallop", "W-wait, is someone there?", seed=1),
        shape_cell("burst", "LOOK OUT!", 40, w=380, h=250, seed=3),
        shape_cell("jagged", "Copy that, over.", seed=1),
    ]


def tail_cell(tail, words, **kw):
    p = canvas()
    to = head(p, 380, 410, i=len(tail) % 4)
    ink(p)
    p.text_size(28)
    p.bubble(210, 180, 320, 200, to=to, gap=GAP, shape=kw.pop("shape", "oval"), tail=tail, text=words, **kw)
    return p


def tails():
    out = [
        tail_cell("speech", "speech: curved wedge"),
        tail_cell("straight", "straight wedge"),
        tail_cell("speech", "bend=-0.35", bend=-0.35),
        tail_cell("chat", "chat swoosh", shape="rounded"),
        tail_cell("thought", "thought puffs", shape="cloud", seed=5),
        tail_cell("thought", "puffs=5, from an oval", puffs=5),
        tail_cell("zigzag", "zigzag: on the radio", shape="rounded"),
        tail_cell("speech", "tail_width=110", tail_width=110),
    ]
    # Two speakers, one bubble.
    p = canvas()
    a = head(p, 110, 420, i=0, look=0.6)
    b = head(p, 400, 420, i=1, look=-0.6)
    ink(p)
    p.text_size(30)
    p.bubble(256, 170, 320, 190, to=[a, b], gap=GAP, text="Both of us, together!")
    out.append(p)
    # Tail pointing up from below.
    p = canvas()
    to = head(p, 120, 110, i=2)
    ink(p)
    p.text_size(28)
    p.bubble(300, 340, 320, 200, to=to, gap=GAP + 30, shape="rounded", text="Tails go any direction.")
    out.append(p)
    return out


def styles():
    out = []
    # Whisper: dashed outline, light text.
    p = canvas()
    to = head(p, 140, 420, i=3)
    p.stroke(INK)
    p.stroke_weight(2.5)
    p.stroke_dash(10, 7)
    p.fill(255)
    p.text_size(26)
    p.text_style("italic")
    p.bubble(280, 190, 320, 200, to=to, gap=GAP, text="psst... over here", text_fill="#55505c")
    out.append(p)
    # Comic shadow.
    p = canvas("#ffd84a")
    to = head(p, 140, 420, i=0)
    ink(p, 4)
    p.text_size(30)
    p.bubble(270, 180, 330, 210, to=to, gap=GAP, shape="rounded", text="With a drop shadow.", shadow=(10, 10))
    out.append(p)
    # Shout: red burst, white words.
    p = canvas("#1d2b53")
    to = head(p, 150, 430, i=1)
    p.stroke("#ffe14d")
    p.stroke_weight(6)
    p.stroke_join(dd.MITER)
    p.fill("#e63946")
    p.text_size(48)
    p.text_weight(900)
    p.bubble(270, 190, 420, 290, to=to, gap=GAP, shape="burst", text="KA-BOOM!", text_fill="white", seed=7, depth=0.34)
    out.append(p)
    # Thick soft pastel.
    p = canvas("#e9f1f7")
    to = head(p, 380, 420, i=2)
    p.stroke("#3d5a80")
    p.stroke_weight(7)
    p.stroke_join(dd.ROUND)
    p.fill("#cfe3f5")
    p.text_size(28)
    p.text_weight(600)
    p.bubble(220, 180, 330, 210, to=to, gap=GAP, shape="squircle", tail="chat", text="Soft pastel chat", text_fill="#3d5a80")
    out.append(p)
    # Robot: jagged green on black.
    p = canvas("#111")
    to = head(p, 140, 430, i=2)
    p.stroke("#39ff88")
    p.stroke_weight(3)
    p.fill("#0d2a1a")
    p.text_font("mono")
    p.text_size(26)
    p.bubble(280, 180, 330, 200, to=to, gap=GAP, shape="jagged", text="BEEP. HELLO, HUMAN.", text_fill="#39ff88")
    out.append(p)
    # Sized to its text: three lengths, no w or h given.
    p = canvas()
    to = head(p, 80, 440, i=0, look=0.7)
    ink(p)
    p.text_size(22)
    p.bubble(110, 270, to=to, gap=GAP, shape="rounded", text="Hi!")
    p.bubble(270, 80, to=to, gap=GAP, shape="rounded", text="Bubbles can size themselves to the words.")
    p.bubble(345, 310, to=to, gap=GAP, shape="oval",
             text="Long lines wrap at max_width, and the oval grows to keep them inside.", max_width=200)
    out.append(p)
    # Inner thought vs speech side by side.
    p = canvas()
    to = head(p, 256, 430, i=1)
    ink(p)
    p.text_size(24)
    p.bubble(130, 180, 210, 150, to=to, gap=GAP, text="Nice hat!")
    p.bubble(380, 150, 230, 170, to=to, gap=GAP, shape="cloud", text="(that hat is awful)", seed=9)
    out.append(p)
    # The outline as a Path: offset, used for a sticker and a clip.
    p = canvas("#f0e6ff")
    b = dd.bubble_path(256, 210, 340, 220, to=(380, 430), shape="cloud", seed=3)
    p.no_stroke()
    p.fill("#7b4fd6")
    p.draw_path(b.offset(14))
    p.fill(255)
    p.draw_path(b.offset(6))
    p.clip_path(b)
    p.fill(p.linear_gradient(0, 90, 0, 440, ["#ffd1e8", "#b9e2ff"]))
    p.draw_path(b)
    p.stroke("#ffffff")
    p.stroke_weight(10)
    for k in range(8):
        p.line(60 + k * 60, 80, 20 + k * 60, 460)
    out.append(p)
    return out


def comic():
    """A small three-panel strip using several bubbles."""
    p = dd.Canvas(1536, 512, density=1.0)
    p.background(PAPER)
    ink(p, 5)
    for k in range(3):
        p.fill("#fffdf8")
        p.rect(24 + k * 504, 24, 480, 464)
    a1 = head(p, 120, 380, i=0, look=0.5)
    b1 = head(p, 400, 380, i=1, look=-0.5)
    ink(p, 3.5)
    p.text_size(24)
    p.bubble(150, 120, 220, 130, to=a1, gap=GAP, shape="oval", text="Did you hear that?")
    p.bubble(360, 220, 200, 110, to=b1, gap=GAP, shape="scallop", text="H-hear what?", seed=2)
    a2 = head(p, 620, 390, i=0, look=0.4)
    ink(p, 3.5)
    p.text_size(22)
    p.bubble(800, 150, 300, 190, to=a2, gap=GAP, shape="cloud", text="Maybe it was just the wind...", seed=4)
    b3 = head(p, 1290, 390, i=1)
    p.stroke(INK)
    p.stroke_weight(5)
    p.fill("#ffe14d")
    p.text_size(56)
    p.text_weight(900)
    p.bubble(1270, 170, 400, 260, to=b3, gap=GAP, shape="burst", text="BOO!", seed=11, text_fill="#e63946")
    return p


def sheet():
    cells = bodies() + tails() + styles()
    labels = ["rect", "rounded", "pill", "oval", "squircle", "wobble", "cloud", "scallop", "burst", "jagged",
              "tail speech", "tail straight", "tail speech bend=-0.35", "tail chat", "tail thought (cloud)",
              "tail thought puffs=5", "tail zigzag", "tail_width=110", "two tails, one bubble", "tail upward",
              "whisper: stroke_dash", "shadow=(10, 10)", "shout: burst, bold", "pastel chat", "robot: jagged, mono",
              "sized to text", "speech and thought", "bubble_path: offset, clip"]
    body = grid(cells, labels, cols=5, cell=W, title=TITLE)
    strip = grid([comic()], ["a strip: oval, scallop, cloud, burst"], cols=1, cell=(1536, 512))
    from PIL import Image

    body, strip = body.convert("RGB"), strip.convert("RGB")
    out = Image.new("RGB", (max(body.width, strip.width), body.height + strip.height), body.getpixel((0, 0)))
    out.paste(body, (0, 0))
    out.paste(strip, ((out.width - strip.width) // 2, body.height))
    return out


PROGRAMS = {}
