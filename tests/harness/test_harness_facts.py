"""Facts check a layout: every named layer, text runs with contrast, and warnings for
ink off the canvas, missing letters, unused props and empty layers."""

from __future__ import annotations

import doodla as dd


@dd.program(size=(400, 300))
def card(p, title: str = "Hello", unused: int = 3):
    p.background("#f3efe5")
    words = p.layer("words")
    words.fill("#2b3a4a")
    words.text_size(30)
    words.text(title + " ☃", 20, 80)
    words.text("Credit", 390, 280, width=100, align="right")
    words.fill("#efe9df")
    words.text("faint", 20, 150)
    blob = p.layer("blob")
    blob.fill(200, 0, 0)
    blob.circle(400, 150, 60)
    p.layer("empty")
    p.pen(dd.vector_text("café — ok ☃", 20, 250, font_size=20, style="script"))


def _has(warnings, *words):
    return any(all(w in x for w in words) for x in warnings)


def test_every_named_layer_has_facts():
    f = dd.render(card, width=400).facts
    assert set(f["layers"]) == {"words", "blob", "empty"}
    w = f["layers"]["words"]
    for key in ("ink_box", "margins", "coverage", "mean_color", "dominant_colors", "touches", "leaves_canvas"):
        assert key in w, key
    assert f["layers"]["blob"]["touches"] == ["right"]


def test_only_still_reports_that_layer():
    f = dd.render(card, width=400, only="blob").facts
    assert list(f["layers"]) == ["blob"]


def test_text_runs_report_contrast():
    f = dd.render(card, width=400).facts
    runs = {r["text"]: r for r in f["text"]}
    assert runs["Hello ☃"]["contrast"] > 7
    assert runs["faint"]["contrast"] < 1.3
    assert f["canvas"]["text_contrast_min"] < 1.3


def test_warnings_name_each_trap():
    w = dd.render(card, width=400).facts["warnings"]
    assert _has(w, "prop 'unused'")
    assert _has(w, "'Credit'", "entirely off the canvas")
    assert _has(w, "'faint'", "low contrast")
    assert _has(w, "no loaded font has", "'☃'")
    assert _has(w, "vector_text", "'é' as 'e'", "'—' as '-'")
    assert _has(w, "vector_text", "'☃'", "'?'")
    assert _has(w, "layer 'empty' drew nothing")
    assert _has(w, "layer 'blob' reaches the right edge")


def test_text_partly_off_the_canvas():
    @dd.program(size=(200, 100))
    def edge(p):
        p.background(255)
        p.fill(0)
        p.text_size(30)
        p.text("Overhang", 150, 60)

    w = dd.render(edge, width=200).facts["warnings"]
    assert _has(w, "'Overhang'", "runs off the canvas at the right edge")


def test_full_bleed_paper_is_not_foreground_leaving_the_canvas():
    @dd.program(size=("5in", "7in"))
    def invite(p):
        p.paper(stock="cotton_rag")
        art = p.layer("art")
        art.fill("#435348")
        art.no_stroke()
        art.rect(40, 40, 100, 100)

    f = dd.render(invite, width=300).facts
    assert f["canvas"]["full_bleed_background"] is True
    assert f["canvas"]["leaves_canvas"] is False
    assert f["layers"]["art"]["leaves_canvas"] is False
    assert not _has(f["warnings"], "edge")


def test_full_bleed_named_layer_is_marked():
    @dd.program(size=(200, 200))
    def wall(p):
        g = p.layer("wall")
        g.background("#402020")
        cable = p.layer("cable")
        cable.stroke(0)
        cable.stroke_weight(4)
        cable.line(100, 100, 220, 100)

    f = dd.render(wall, width=200).facts
    assert f["layers"]["wall"]["full_bleed"] is True
    assert f["layers"]["cable"]["full_bleed"] is False
    assert _has(f["warnings"], "layer 'cable' reaches the right edge")
    assert not _has(f["warnings"], "layer 'wall'")


def test_readme_facts_example_is_true():
    @dd.program(size=("5in", "7in"))
    def invite(p, names: str = "Anna & Jon", ink: dd.Color = "#1b1b3a",
               glow: float = dd.prop(12, min=0, max=60, doc="Halo size."), seed: int = 7):
        p.background("#f7f1e6")
        halo = p.layer("halo", blend="screen")
        halo.fill("#ffd9a0")
        halo.ellipse(p.width / 2, 200, 220, 220)
        halo.blur(glow)
        p.fill(ink)
        p.text_size(28)
        p.text_align("center")
        p.text(names, p.width / 2, 210)

    img = dd.render(invite, props={"names": "Ada & Lin"}, long_edge=1024)
    halo = img.facts["layers"]["halo"]
    assert halo["ink_box"] and halo["clear_rect"] and halo["coverage"] > 0
    assert img.height == 1024


def test_inherited_thick_stroke_on_text_is_flagged():
    @dd.program(size=(200, 200))
    def sticker(p):
        p.background(255)
        g = p.layer("badge")
        g.stroke("#f7e8c8")
        g.stroke_weight(2.2)
        g.no_fill()
        g.circle(100, 100, 150)
        g.fill("#f7e8c8")
        g.text_size(14)
        g.text_on_circle("GO OUTSIDE", (100, 100), 60)

    w = dd.render(sticker, width=200).facts["warnings"]
    assert _has(w, "'GO OUTSIDE'", "outlined by the canvas stroke", "no_stroke()")
