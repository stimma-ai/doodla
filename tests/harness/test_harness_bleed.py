"""Print-shop renders: bleed past the trim, the safe area, and their facts."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd

NAVY = (29, 53, 87)


@dd.program(size=("3.5in", "2in"))
def card(p, style: str = "background", name: str = "Ada Lovelace", x: float = 30.0):
    if style == "background":
        p.background(*NAVY)
    elif style == "trim_rect":
        p.background(255)
        p.no_stroke()
        p.fill(*NAVY)
        p.rect(0, 0, p.width, p.height)
    elif style == "bleed_rect":
        p.no_stroke()
        p.fill(*NAVY)
        p.rect(*p.bleed_box)
    elif style == "sticker":
        p.no_stroke()
        p.fill(*NAVY)
        p.circle(p.width / 2, p.height / 2, 100)
    p.fill(255)
    p.no_stroke()
    p.text_size(18)
    p.text(name, x, 60)


def _u8(img) -> np.ndarray:
    return np.round(img.numpy() * 255).astype(int)


def test_bleed_grows_the_picture_and_keeps_the_trim():
    plain = dd.render(card, dpi=300)
    bled = dd.render(card, dpi=300, bleed=True)
    b = 38  # 0.125 in at 300 dpi, rounded up to whole pixels
    assert (plain.width, plain.height) == (1050, 600)
    assert (bled.width, bled.height) == (1050 + 2 * b, 600 + 2 * b)
    assert bled.trim == (b, b, 1050, 600)
    assert bled.bleed == pytest.approx(b / (300 / 72))
    assert bled.origin == pytest.approx((-bled.bleed, -bled.bleed))
    assert bled.dpi == pytest.approx(300)
    a = bled.numpy()[b:b + 600, b:b + 1050]
    assert np.abs(a - plain.numpy()).max() < 1e-3
    assert (_u8(bled)[0, 0, :3] == NAVY).all()


def test_bleed_lengths():
    assert dd.render(card, dpi=300, bleed="3mm").trim[0] == 36  # 3 mm = 35.4 px
    assert dd.render(card, dpi=72, bleed=9).trim[0] == 9  # document units (points)
    assert dd.render(card, dpi=300, bleed=0).trim == (0, 0, 1050, 600)
    with pytest.raises(ValueError, match="length"):
        dd.render(card, dpi=72, bleed="-1in")
    with pytest.raises(ValueError, match="region"):
        dd.render(card, dpi=72, bleed=True, region=(0, 0, 10, 10))


def test_program_sees_boxes():
    seen = {}

    @dd.program(size=("4in", "6in"), safe="0.25in")
    def boxes(p):
        seen.update(trim=p.trim_box, bleed=p.bleed_box, safe=p.safe_box, b=p.bleed, w=p.width)
        p.background(255)

    dd.render(boxes, dpi=72)
    assert seen["b"] == 0 and seen["bleed"] == seen["trim"] == (0, 0, 288, 432)
    assert seen["safe"] == (18, 18, 252, 396)
    dd.render(boxes, dpi=72, bleed=True)
    assert seen["w"] == 288 and seen["b"] == 9
    assert seen["bleed"] == (-9, -9, 306, 450)


def test_background_fills_the_bleed_without_a_warning():
    img = dd.render(card, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert not [w for w in img.warnings if "stops at the trim" in w]


def test_art_stopping_at_the_trim_is_reported_and_extended():
    img = dd.render(card, {"style": "trim_rect"}, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == ["top", "bottom", "left", "right"]
    assert [w for w in img.warnings if "stops at the trim" in w]
    px = _u8(img)
    # The white page behind the rectangle gave way to the rectangle's edge pixels.
    for y, x in ((0, 0), (0, img.width // 2), (img.height - 1, img.width - 1), (img.height // 2, 0)):
        assert (px[y, x, :3] == NAVY).all(), (y, x)


def test_bleed_box_art_is_clean():
    img = dd.render(card, {"style": "bleed_rect"}, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert (_u8(img)[0, 0, :3] == NAVY).all()


def test_transparent_edges_stay_transparent():
    img = dd.render(card, {"style": "sticker"}, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert img.numpy()[0, 0, 3] == 0


def test_text_outside_the_safe_area_warns():
    near = dd.render(card, {"x": 4.0}, dpi=72)
    assert near.facts["print"]["outside_safe"][0]["edges"] == ["left"]
    assert [w for w in near.warnings if "safe margin (0.125 in)" in w and "left edge" in w]
    fine = dd.render(card, {"x": 30.0}, dpi=72)
    assert fine.facts["print"]["outside_safe"] == []
    assert not [w for w in fine.warnings if "safe margin" in w]


def test_named_layer_near_the_trim_warns_but_edge_art_does_not():
    @dd.program(size=("3in", "3in"))
    def logo(p):
        p.background(255)
        g = p.layer("logo")
        g.fill(0)
        g.circle(8, 100, 8)
        band = p.layer("band")
        band.fill(0)
        band.rect(-20, 150, 300, 10)

    img = dd.render(logo, dpi=72)
    names = [e.get("layer") for e in img.facts["print"]["outside_safe"]]
    assert names == ["logo"]


def test_plain_documents_have_no_print_facts():
    @dd.program(size=(400, 300))
    def screen(p):
        p.background(0)
        p.fill(255)
        p.text("edge", 1, 20)

    assert "print" not in dd.render(screen, width=200).facts
    assert "print" in dd.render(screen, width=200, bleed=True).facts


def test_named_layers_cover_the_bleed():
    @dd.program(size=("2in", "2in"))
    def layered(p):
        p.layer("wash").background(200, 30, 30)

    img = dd.render(layered, dpi=72, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert _u8(img)[0, 0, 0] == 200


def test_a_gradient_toward_the_trim_is_not_a_stop():
    @dd.program(size=("2in", "2in"))
    def fade(p):
        x, y, w, h = p.bleed_box
        p.no_stroke()
        for i in range(int(h) + 1):  # dark at the bleed's top edge, light 40 pt down
            p.fill(min(255, int(255 * i / 40)))
            p.rect(x, y + i, w, 1)

    img = dd.render(fade, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert _u8(img)[0, 100, 0] < 10  # the authored bleed is kept


def test_a_gradient_into_the_bleed_is_not_a_stop():
    @dd.program(size=("4in", "1in"))
    def ramp(p):
        x, y, w, h = p.bleed_box
        for i in range(int(w) + 1):
            p.stroke(int(255 * i / w))
            p.line(x + i, y, x + i, y + h)

    img = dd.render(ramp, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == []
    assert not [w for w in img.warnings if "stops at the trim" in w]


def test_only_the_stretch_that_stops_is_filled():
    @dd.program(size=("4in", "2in"))
    def band(p):
        p.background(255)
        x, y, w, h = p.bleed_box
        p.no_stroke()
        p.fill(200, 0, 0)
        p.rect(x, 20, 80, h - 20)  # red runs off the top-left corner into the bleed
        p.fill(0, 0, 200)
        p.rect(150, 0, 60, 40)  # blue stops at the top trim

    img = dd.render(band, dpi=150, bleed=True)
    assert img.facts["print"]["stops_at_trim"] == ["top"]
    px = _u8(img)
    b = img.trim[0]
    d = img.density
    top = px[1]
    assert (top[int(b + 180 * d), :3] == (0, 0, 200)).all()  # filled above the blue box
    assert (top[int(b + 250 * d), :3] == (255, 255, 255)).all()  # white page carries on
    assert (px[int(b + 100 * d), 1, :3] == (200, 0, 0)).all()  # the red's own bleed is kept
