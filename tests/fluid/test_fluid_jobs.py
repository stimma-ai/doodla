"""The common jobs, one call each with the defaults."""

import numpy as np

import doodla as dd

WIDTH = 150


def job(make, background=(246, 244, 238), paper=None):
    @dd.program(size=(300, 300), inch=100)
    def prog(p):
        p.background(*background)
        if paper:
            p.paper(paper)
        sheet = paper or None
        f = dd.fluid(paper=sheet) if sheet else dd.fluid(absorbency=0)
        make(f)
        p.draw_fluid(f)

    return dd.render(prog, width=WIDTH).numpy()[..., :3]


def ink(img):
    return img.mean(-1) < 0.6


def test_an_ink_splatter_here():
    img = job(lambda f: f.splatter((150, 150)), paper="hot_press")
    dark = ink(img)
    assert dark[70:80, 70:80].mean() > 0.5, "a body where it hits"
    ys, xs = np.nonzero(dark)
    assert np.hypot(xs - 75, ys - 75).max() > 25, "droplets fly out"


def test_paint_dripping_from_this_edge():
    img = job(lambda f: f.drip([[20, 40], [280, 40]], color="#b5172b"))
    red = (img[..., 0] - img[..., 1]) > 0.3
    rows = np.nonzero(red.any(1))[0]
    assert rows.min() < 25 and rows.max() > 45, "drips run down from the band"
    assert red[60:].sum() < red[:40].sum(), "thin drips below a full band"


def test_a_poured_paint_background_in_these_colors():
    colors = ["#13315c", "#f2c14e", "#f78154", "#faf3dd"]
    img = job(lambda f: f.cover(color=colors), background=(40, 40, 40))
    covered = np.abs(img - 40 / 255).sum(-1) > 0.1
    assert covered.mean() > 0.7
    want = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in colors])
    near = [(np.abs(img[covered] - w).sum(-1) < 0.3).mean() for w in want]
    assert min(near) > 0.03, near


def test_an_ink_drop_blooming_on_wet_paper():
    img = job(lambda f: f.bloom((150, 150)), paper="cold_press")
    dark = img.mean(-1) < 0.75
    ys, xs = np.nonzero(dark)
    size = max(xs.max() - xs.min(), ys.max() - ys.min()) * 2
    assert size > 9 / 25.4 * 100 * 1.2, "it feathers out past the drop"


def test_glossy_resin_letters():
    seen = {}

    @dd.program(size=(300, 300), inch=100)
    def prog(p):
        p.background(240, 236, 228)
        f = dd.fluid(absorbency=0)
        f.fill(dd.text_field("pour", x=150, y=150, align="center", valign="center", font_size=120), liquid="resin")
        p.draw_fluid(f)
        seen.update(dd.fluid_film(f))

    img = dd.render(prog, width=WIDTH).numpy()[..., :3]
    height = np.asarray(seen["height"].numpy())
    letters = np.asarray(seen["coverage"].numpy()) > 0.5
    assert 0.05 < letters.mean() < 0.4
    assert height[letters].mean() > 0, "a thick glossy layer"
    assert (img[..., 2] < img[..., 0] - 0.1).mean() > 0.03, "amber letters"
