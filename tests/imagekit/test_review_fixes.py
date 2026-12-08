"""Regression tests: mixing grown layers, region renders, allocation guards and the
smaller correctness fixes in the imagekit ops."""

import numpy as np
import pytest

import doodla as dd


def red(w=32, h=32):
    return dd.Layer(w, h, background="red")


def doc_crop(img, x, y, w, h, d=1):
    """Document rectangle of a full render, as a pixel crop."""
    a = img.numpy()
    return a[int(y * d) : int((y + h) * d), int(x * d) : int((x + w) * d)]


# ---- mixing ops that grow the layer -------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda l, **k: l.frame(style="print", **k),
        lambda l, **k: l.sticker(border=6, shadow=0, **k),
        lambda l, **k: l.shadow(**k),
    ],
)
def test_amount_mixes_a_layer_that_grew(call):
    full = call(red())
    half = call(red(), amount=0.5)
    assert half.extent == full.extent
    a, b = full.numpy(premultiplied=True), half.numpy(premultiplied=True)
    # Where the original had nothing, half the effect remains.
    assert np.allclose(b[0, 0], 0.5 * a[0, 0], atol=1e-5)
    # A mask covering only the original picture keeps the grown parts untouched by mix.
    m = call(red(), mask=red())
    assert m.extent == full.extent


# ---- region renders match the full render -------------------------------------------


@dd.program(size=(256, 192))
def framed_canvas(p):
    p.background(0, 0, 255)
    p.no_stroke()
    p.fill(255, 0, 0)
    p.rect(20, 10, 20, 20)
    p.frame(style="print", size=10, age=0)


def test_region_render_crops_by_document_position_after_the_origin_moves():
    r = dd.render(framed_canvas, density=1, region=(20, 10, 20, 20)).numpy()
    assert r.shape == (20, 20, 4)
    assert (r[..., 0] > 0.9).mean() > 0.99


@dd.program(size=(256, 192))
def framed_layer(p):
    p.background(0, 0, 255)
    g = p.layer("photo")
    g.no_stroke()
    g.fill(255, 0, 0)
    g.rect(100, 80, 40, 30)
    g.frame(style="print", size=10, age=0)


def test_named_layer_that_moved_composites_at_its_document_position():
    full = dd.render(framed_layer, density=1)
    a = full.numpy()
    assert a.shape == (192, 256, 4)
    ys, xs = np.nonzero((a[..., 0] > 0.9) & (a[..., 2] < 0.1))
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (100, 139, 80, 109)
    only = dd.render(framed_layer, density=1, only="photo").numpy()
    assert only.shape == (192, 256, 4)
    assert only[95, 120, 3] > 0.99 and only[5, 5, 3] == 0
    reg = dd.render(framed_layer, density=1, region=(95, 75, 20, 20)).numpy()
    assert np.abs(reg - doc_crop(full, 95, 75, 20, 20)).max() < 1e-4


@dd.program(size=(256, 192))
def stacked(p):
    c = dd.collage([dd.Layer(32, 32, background="red")], layout="stack", jitter=0, rotation=0, shadow="none")
    p.paste(c)


def test_collage_centers_on_the_document_not_the_region():
    full = dd.render(stacked, density=1)
    a = full.numpy()
    ys, xs = np.nonzero(a[..., 3] > 0.5)
    assert (xs.min(), xs.max() + 1, ys.min(), ys.max() + 1) == (112, 144, 80, 112)
    reg = dd.render(stacked, density=1, region=(145, 90, 20, 20)).numpy()
    assert reg[..., 3].sum() == 0
    reg = dd.render(stacked, density=1, region=(100, 70, 30, 30)).numpy()
    assert np.abs(reg - doc_crop(full, 100, 70, 30, 30)).max() < 1e-4


@dd.program(size=(256, 192))
def washi(p):
    p.tape(style="washi", center=(140, 95), width=25, length=70)


def test_washi_texture_is_the_same_in_a_region():
    full = dd.render(washi, density=2)
    reg = dd.render(washi, density=2, region=(125, 90, 20, 10)).numpy()
    assert np.abs(reg - doc_crop(full, 125, 90, 20, 10, d=2)).max() < 1e-4


# ---- sticker -------------------------------------------------------------------------


def test_large_smoothing_radius_keeps_a_die_cut_border():
    lay = red().sticker(border=2, smooth=100, shadow=0)
    a = lay.numpy()
    assert a[0, 0, 3] == 0 and a[-1, -1, 3] == 0
    ys, xs = np.nonzero(a[..., 3] > 0.5)
    assert xs.max() - xs.min() + 1 <= 38 and ys.max() - ys.min() + 1 <= 38


def test_peeled_flap_is_not_clipped_by_the_layer_edge():
    def peeled(margin):
        a = np.zeros((32 + 2 * margin, 256 + 2 * margin, 4), np.float32)
        a[margin : margin + 32, margin : margin + 256] = (1, 0, 0, 1)
        lay = dd.Layer.from_numpy(a)
        lay.sticker(border=2, smooth=0, peel=0.5, shadow=1, seed=1)
        return lay

    tight, padded = peeled(0), peeled(100)
    ex_t, ex_p = tight.extent, padded.extent
    # Everything the padded render drew fits in the tight render's extent.
    pa = padded.numpy()
    ys, xs = np.nonzero(pa[..., 3] > 0.01)
    x0 = ex_p[0] + xs.min() - 100
    y0 = ex_p[1] + ys.min() - 100
    x1 = ex_p[0] + xs.max() + 1 - 100
    y1 = ex_p[1] + ys.max() + 1 - 100
    assert x0 >= ex_t[0] and y0 >= ex_t[1]
    assert x1 <= ex_t[0] + ex_t[2] and y1 <= ex_t[1] + ex_t[3]


def test_peel_with_shadow_zero_casts_nothing_on_the_page():
    a = red().sticker(border=2, peel=0.3, shadow=0).numpy()
    dark_out = (a[..., 3] > 0.01) & (a[..., :3].max(-1) < 0.05 * a[..., 3] + 1e-6)
    assert dark_out.sum() == 0


def test_translucent_border_and_frame_colors_are_translucent():
    s = red().sticker(border=4, shadow=0, color="#ffffff00").numpy()
    f = red().frame(style="print", size=6, age=0, color="#ffffff00").numpy()
    assert s[..., 3].max() <= 1.0 and s[0:2, :, 3].max() == 0
    assert f[0:4, :, 3].max() == 0
    half = red().frame(style="print", size=6, age=0, color="#ffffff80").numpy()
    assert 0.45 < half[3, 16, 3] < 0.55


# ---- allocation guards ---------------------------------------------------------------


def test_absurd_sizes_are_refused_not_allocated():
    with pytest.raises(ValueError, match="frame"):
        red().frame(style="print", size=100000)
    with pytest.raises(ValueError, match="shadow"):
        red().shadow(distance=100000, blur=100000)
    with pytest.raises(ValueError, match="tape"):
        dd.Layer(32, 32).tape(center=(16, 16), width=100000)


def test_paste_far_larger_than_the_layer_only_touches_the_layer():
    big = dd.Layer(32, 32).paste(red(), center=(16, 16), width=100000)
    assert np.allclose(big.numpy()[..., 0], 1.0)
    # A shadow tile only covers what reaches the layer: a big picture with a modest
    # shadow is fine; a shadow blurred over thousands of pixels is refused cleanly.
    big = dd.Layer(32, 32).paste(red(), center=(16, 16), width=3000, shadow="contact")
    assert np.allclose(big.numpy()[..., 0], 1.0)
    with pytest.raises(ValueError, match="paste"):
        dd.Layer(32, 32).paste(red(), center=(16, 16), width=100000, shadow="drop")


# ---- smaller fixes -------------------------------------------------------------------


def test_long_shadow_blur_softens():
    sharp = red().shadow(style="long", shadow_angle=0, distance=20, blur=0).numpy()
    soft = red().shadow(style="long", shadow_angle=0, distance=20, blur=10)
    ex = soft.extent
    s = soft.numpy()
    # A row just above the object picks up some of the blurred shadow.
    y = int(-1 - ex[1])
    x = int(40 - ex[0])
    assert s[y, x, 3] > 0.01
    assert sharp[..., 3].max() <= 1.0


def test_paste_resamples_in_linear_light():
    a = np.zeros((1, 2, 4), np.float32)
    a[0, 1, :3] = 1
    a[..., 3] = 1
    img = dd.Layer.from_numpy(a)
    out = dd.Layer(4, 4).paste(img, center=(2.5, 2.5)).numpy()
    assert out[2, 2, 0] > 0.7
    out = dd.Layer(4, 4).paste(img, center=(2.5, 2.5), linear=False).numpy()
    assert abs(out[2, 2, 0] - 0.5) < 0.01


def test_clear_tape_stays_valid_premultiplied():
    a = dd.Layer(64, 64).tape(style="clear", center=(32, 32), width=24, length=48).numpy(premultiplied=True)
    assert a[..., 3].max() > 0.1
    assert (a[..., :3] <= a[..., 3:4] + 1e-5).all()


def test_torn_one_side_leaves_gaps_empty():
    a = np.zeros((64, 160, 4), np.float32)
    a[8:56, 8:40] = (1, 0, 0, 1)
    a[8:56, 120:152] = (1, 0, 0, 1)
    lay = dd.Layer.from_numpy(a).trim(style="torn", size=10, sides="top", seed=1)
    assert lay.numpy()[:, 60:100, 3].max() < 0.01


def test_zero_size_photo_corners_draw_nothing():
    a = dd.Layer(16, 16).photo_corners(rect=(8.5, 8.5, 4, 4), size=0).numpy()
    assert np.isfinite(a).all() and a.max() == 0


def test_palette_sees_both_colors_of_fine_stripes():
    a = np.zeros((256, 256, 4), np.float32)
    a[..., 3] = 1
    a[:, 0::2, 0] = 1
    a[:, 1::2, 2] = 1
    pal = dd.palette(dd.Layer.from_numpy(a), n=2)
    assert sorted(pal["colors"]) == ["#0000ff", "#ff0000"]
    assert all(0.4 < w < 0.6 for w in pal["weights"])


def test_auto_collage_page_holds_the_shadow():
    c = dd.collage([dd.Layer(120, 120, background="red")], layout="stack", rotation=0, jitter=0, shadow="lifted")
    a = c.numpy()
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    assert edge[:, 3].max() < 0.004


def test_collage_like_sets_the_page():
    page = dd.Layer(200, 100)
    c = dd.collage([red()], like=page)
    assert c.extent == page.extent


def test_slide_mount_is_square_at_every_density():
    a = np.ones((100, 99, 4), np.float32)
    for d in (1, 2):
        big = np.repeat(np.repeat(a, d, 0), d, 1)
        lay = dd.Layer.from_numpy(big, density=d).frame(style="slide", size=1)
        assert lay.width == lay.height


# ---- one-call jobs -------------------------------------------------------------------


def photo(w=60, h=80):
    a = np.ones((h, w, 4), np.float32)
    a[..., 0] = np.linspace(0.2, 0.8, w)[None, :]
    a[..., 1] = 0.4
    a[..., 2] = 0.3
    return dd.Layer.from_numpy(a)


def test_place_photo_tilts_shadows_and_is_seeded():
    a = dd.Layer(200, 200, background="white").place_photo(photo(), center=(100, 100), seed=3).numpy()
    b = dd.Layer(200, 200, background="white").place_photo(photo(), center=(100, 100), seed=3).numpy()
    assert np.array_equal(a, b)
    # Tilted: the photo's straight top edge no longer lines up with a pixel row.
    dark = a[..., 1] < 0.5
    ys, xs = np.nonzero(dark)
    top_left = ys[xs == xs.min()].min()
    top_right = ys[xs == xs.max()].min()
    assert abs(int(top_left) - int(top_right)) >= 2
    # A shadow on the white page just below the photo.
    below = a[143:150, 75:135]
    assert below[..., 0].min() < 0.95 and (below[..., 1] > 0.5).all()


@pytest.mark.parametrize("fix", ["tape", "tapes", "corners", "pin", "clip"])
def test_place_photo_fixes_draw_past_the_photo(fix):
    plain = dd.Layer(240, 240, background="white").place_photo(photo(), center=(120, 130), angle=0, fix="none",
                                                              _inch=100).numpy()
    held = dd.Layer(240, 240, background="white").place_photo(photo(), center=(120, 130), angle=0, fix=fix,
                                                             _inch=100).numpy()
    diff = np.abs(held - plain).max(-1) > 0.05
    assert diff.sum() > 20
    ys, xs = np.nonzero(diff)
    # Something holds the top of the photo (its top edge is at y = 90).
    assert ys.min() < 100


def test_instant_frame_caption_is_written_in_the_bottom_border():
    def framed(**kw):
        return photo(120, 120).frame(style="instant", seed=2, **kw).numpy()

    plain, cap = framed(), framed(caption="summer '24")
    assert plain.shape == cap.shape
    h = cap.shape[0]
    diff = np.abs(cap - plain).max(-1) > 0.1
    ys, xs = np.nonzero(diff)
    assert len(ys) > 50
    assert ys.min() > h * 0.7
    # Blue ballpoint ink by default.
    inked = cap[diff]
    assert (inked[:, 2] > inked[:, 0]).mean() > 0.8


@dd.program(size=(700, 500), inch=100)
def scrap(p):
    p.background(200, 160, 110)
    pics = [photo(60 + 10 * i, 80 - 5 * i) for i in range(6)]
    p.paste(dd.collage(pics, layout="scrapbook", seed=2))


def test_scrapbook_fills_the_page_and_matches_in_a_region():
    full = dd.render(scrap, density=1)
    a = full.numpy()
    kraft = np.array([200, 160, 110]) / 255
    changed = np.abs(a[..., :3] - kraft).max(-1) > 0.08
    ys, xs = np.nonzero(changed)
    assert (xs.max() - xs.min()) > 0.6 * 700 or (ys.max() - ys.min()) > 0.6 * 500
    reg = dd.render(scrap, density=1, region=(300, 200, 40, 40)).numpy()
    assert np.abs(reg - doc_crop(full, 300, 200, 40, 40)).max() < 1e-4


def test_palette_feeds_type_gradients_and_matching():
    pal = dd.palette(photo(), n=4)
    c = dd.Canvas(100, 60)
    c.background(c.linear_gradient(0, 0, 0, 60, [pal["lightest"], pal["colors"][1]]))
    c.fill(pal["accent"])
    c.text_size(20)
    c.text("Hi", 10, 40)
    other = photo()
    other.match_color(palette=pal["colors"])
    assert np.isfinite(c.numpy()).all() and np.isfinite(other.numpy()).all()
