import numpy as np
import pytest
from conftest import assert_deterministic

import doodla as dd
from doodla import inputs

PROCESSES = ["letterpress", "riso", "screenprint", "offset_print", "newsprint", "photocopy", "stamp", "woodblock",
             "linocut"]


def square(n=96, lo=0.25, hi=0.75):
    a = np.zeros((n, n), np.float32)
    a[int(n * lo):int(n * hi), int(n * lo):int(n * hi)] = 1
    return dd.Field(a, extent=(0.0, 0.0, float(n), float(n)))


def stock(n=96, color="white"):
    return dd.Layer(n, n, background=color)


@pytest.mark.parametrize("op", PROCESSES)
def test_each_process_inks_the_art_and_leaves_the_paper(op):
    layer = stock()
    getattr(layer, op)(square(), _inch=25.0, **({"burn": 0} if op == "photocopy" else {}))
    g = layer.numpy()[..., 1]
    assert g[36:60, 36:60].mean() < 0.55, op
    assert g[:12, :12].mean() > 0.8, op


def test_translucent_inks_overprint_to_their_mix():
    layer = stock(64)
    art = square(64, 0.0, 1.0)
    layer.riso(art, ink="yellow", misregister=0, _inch=25.0)
    layer.riso(art, ink="aqua", misregister=0, _inch=25.0)
    r, g, b = layer.numpy()[16:48, 16:48, :3].reshape(-1, 3).mean(0)
    assert g > r + 0.15 and g > b + 0.15, (r, g, b)


def test_opaque_screenprint_covers_dark_stock():
    layer = stock(64, "#202838")
    layer.screenprint(square(64, 0.0, 1.0), ink="white", misregister=0, pinholes=0, _inch=25.0)
    assert layer.numpy()[16:48, 16:48, 0].mean() > 0.75


def test_paper_fields_drive_contact():
    smooth = dd.Layer(128, 128)
    rough = dd.Layer(128, 128)
    smooth.paper("hot_press", _inch=25.0, _seed=1)
    rough.paper("rough", _inch=25.0, _seed=1)
    fields = dd.paper_sheet("rough", _inch=25.0, _seed=1, like=rough)
    art = square(128, 0.0, 1.0)
    smooth.paper("hot_press", _inch=25.0, _seed=1)
    smooth.letterpress(art, paper=dd.paper_sheet("hot_press", like=smooth, _inch=25.0, _seed=1), _inch=25.0)
    rough.letterpress(art, paper=fields, pressure=0.4, _inch=25.0)

    def voids(layer):
        return (layer.numpy()[..., 1] > 0.6).mean()

    assert voids(rough) > voids(smooth) + 0.01


def test_color_image_offset_separates_to_cmyk_and_keeps_its_hue():
    a = np.ones((64, 64, 4), np.float32)
    a[..., 0], a[..., 1], a[..., 2] = 0.85, 0.2, 0.2
    img = dd.Layer.from_numpy(a)
    layer = stock(64)
    layer.offset_print(img, misregister=0, _inch=25.0)
    r, g, b = layer.numpy()[..., :3].reshape(-1, 3).mean(0)
    assert r > g + 0.3 and r > b + 0.3, (r, g, b)


def test_separate_returns_inks_and_coverage():
    a = np.ones((32, 32, 4), np.float32)
    a[:, :16, :3] = (1.0, 0.3, 0.6)
    a[:, 16:, :3] = (0.0, 0.5, 0.55)
    plates = dd.separate(image=dd.Layer.from_numpy(a), count=2)
    assert len(plates) == 2
    for p in plates:
        assert p["ink"].startswith("#") and isinstance(p["coverage"], dd.Field)
    assert len(dd.separate(image=dd.Layer.from_numpy(a), inks="cmyk")) == 4


def test_halftone_filter_keeps_the_mean_tone():
    a = np.ones((128, 128, 4), np.float32)
    a[..., :3] = 0.6
    layer = dd.Layer.from_numpy(a)
    layer.halftone(lpi=12, paper_color="white", _inch=100.0)
    px = layer.numpy()[..., 0]
    lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)  # noqa: E731
    assert abs(lin(px).mean() - lin(0.6)) < 0.04
    assert ((px > 0.25) & (px < 0.8)).mean() < 0.4, "dots, not a flat gray"


def test_unknown_ink_suggests_a_name():
    with pytest.raises(ValueError, match="ink"):
        stock(16).riso(square(16), ink="pnik")


@dd.program(size=("2in", "1.5in"))
def two_color(p, seed: int = 3):
    p.paper("recycled")
    fields = dd.paper_sheet("recycled", like=p)
    a = p.create_graphics(p.width, p.height)
    a.no_stroke()
    a.fill(0)
    a.circle(p.width * 0.4, p.height * 0.5, p.height * 0.7)
    p.riso(a, ink="pink", paper=fields)
    t = p.text_field("Aa", p.width * 0.35, p.height * 0.8, font_size=p.height * 0.6, font="serif", weight=700)
    p.letterpress(t, ink="navy", paper=fields)


def test_region_render_matches_the_full_render():
    full = dd.render(two_color, density=2.0, facts=False).numpy()
    x, y, w, h = 40.0, 30.0, 50.0, 40.0
    part = dd.render(two_color, density=2.0, region=(x, y, w, h), facts=False).numpy()
    ref = full[int(y * 2):int((y + h) * 2), int(x * 2):int((x + w) * 2)]
    assert part.shape == ref.shape
    assert np.abs(part - ref).max() < 1e-4


def test_deterministic_across_threads():
    assert_deterministic(
        """
        import doodla as dd
        import numpy as np
        a = np.zeros((80, 80), np.float32); a[20:60, 10:70] = 1
        img = dd.Layer(80, 80, background="white")
        img.riso(dd.Field(a, extent=(0.0, 0.0, 80.0, 80.0)), ink="pink", _inch=25.0)
        img.newsprint(dd.Field(a.T.copy(), extent=(0.0, 0.0, 80.0, 80.0)), _inch=25.0)
        """
    )


@dd.program(size=("2in", "1.5in"))
def preview_card(p, process: str = "riso", seed: int = 5):
    p.paper("cotton_rag")
    fields = dd.paper_sheet("cotton_rag", like=p)
    g = p.create_graphics(p.width, p.height)
    g.image(inputs.photo("pearl-earring", 256), 0, 0, p.width, p.width)
    getattr(p, process)(g, paper=fields)
    t = p.text_field("Ag", p.width * 0.55, p.height * 0.8, font_size=p.height * 0.5, font="serif", weight=700)
    getattr(p, process)(t, ink="red", paper=fields)


@pytest.mark.parametrize("process", ["riso", "letterpress", "offset_print", "screenprint", "newsprint"])
def test_preview_matches_a_downsampled_final(process):
    # Dots average optically, in linear light, as the renderer's own band limit does.
    def lin(v):
        v = np.clip(v, 0, 1)
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

    def enc(v):
        return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1 / 2.4) - 0.055)

    lo = dd.render(preview_card, {"process": process}, width=144, facts=False).numpy()[..., :3]
    hi = lin(dd.render(preview_card, {"process": process}, width=576, facts=False).numpy()[..., :3])
    hi = enc(hi.reshape(lo.shape[0], 4, lo.shape[1], 4, 3).mean((1, 3)))
    k = 8  # compare what the eye sees at a glance: 8-pixel blocks of the preview
    h, w = lo.shape[0] // k * k, lo.shape[1] // k * k

    def blocks(a):
        return a[:h, :w].reshape(h // k, k, w // k, k, 3).mean((1, 3))

    err = np.abs(blocks(lo) - blocks(hi)).mean()
    assert err < 0.03, f"{process}: {err:.4f}"


def test_halftone_tone_accuracy_and_dot_gain():
    def lin(v):
        v = np.clip(v, 0.0, 1.0)
        return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

    for screen in ("halftone", "stochastic"):
        for target_ink in (0.15, 0.5, 0.85, 0.92):
            srgb_gray = (1.0 - target_ink) ** (1.0 / 2.2)
            a = np.ones((160, 160, 4), np.float32)
            a[..., :3] = srgb_gray
            layer = dd.Layer.from_numpy(a)
            expected = 1.0 - lin(layer.numpy()[0, 0, 0])
            layer.halftone(lpi=20, screen=screen, ink="#000000", paper_color="#ffffff", _inch=100.0, _seed=3)
            actual = 1.0 - lin(layer.numpy()[..., 0]).mean()
            assert abs(actual - expected) < 0.005, f"{screen} tone {expected:.4f} -> {actual:.4f}"

    # Explicit dot gain shifts a 50% screen tone by +gain.
    a = np.ones((160, 160, 4), np.float32)
    a[..., :3] = 0.7353569  # linear 0.5
    layer = dd.Layer.from_numpy(a)
    layer.halftone(lpi=20, gain=0.15, ink="#000000", paper_color="#ffffff", _inch=100.0, _seed=3)
    actual = 1.0 - lin(layer.numpy()[..., 0]).mean()
    assert abs(actual - 0.65) < 0.01, f"gain=0.15 gave {actual:.4f}"


def test_portrait_auto_inks_keep_warm_skin():
    photo = inputs.photo("pearl-earring", 256)
    arr = photo.numpy()
    h, w = arr.shape[:2]
    crops = [
        photo,
        dd.Layer.from_numpy(arr[int(h * 0.15):int(h * 0.65), int(w * 0.25):int(w * 0.72)].copy()),
        dd.Layer.from_numpy(arr[int(h * 0.22):int(h * 0.56), int(w * 0.30):int(w * 0.65)].copy()),
    ]
    # Teal and green inks turn warm skin tones muddy/green on portrait crops.
    forbidden = {"#00838e", "#008a5c", "#008b8b", "#1b7b4e"}
    for crop in crops:
        for count in (2, 3):
            inks = {p["ink"].lower() for p in dd.separate(image=crop, count=count)}
            assert inks.isdisjoint(forbidden), f"count={count} picked {inks}"


def test_paper_tooth_drives_valley_voids_and_letterpress_squash_ring():
    art = square(160, 0.0, 1.0)
    voids = {}
    for stock_name in ("vellum", "handmade"):
        layer = dd.Layer(160, 160)
        layer.paper(stock_name, _inch=100.0, _seed=2)
        fields = dd.paper_sheet(stock_name, _inch=100.0, _seed=2, like=layer)
        layer.letterpress(art, paper=fields, pressure=0.62, deboss=0, _inch=100.0, _seed=2)
        voids[stock_name] = (layer.numpy()[16:-16, 16:-16, 1] > 0.45).mean()
    assert voids["vellum"] < 0.005, voids
    assert voids["handmade"] > 0.03, voids

    # Letterpress squash produces a denser rim just inside the shape edge.
    box = square(160, 0.25, 0.75)
    rim_vals = {}
    for sq in (0.0, 0.8):
        layer = stock(160)
        layer.letterpress(box, ink="red", squash=sq, deboss=0, pressure=1.0, tooth=0.0, mottle=0.0, _inch=100.0)
        r = layer.numpy()[..., 0]
        # Inside edge strip vs interior center (darker rim has lower reflectance).
        rim_vals[sq] = float(r[40:42, 50:110].mean() - r[70:90, 70:90].mean())
    assert rim_vals[0.8] < rim_vals[0.0] - 0.02, rim_vals


def test_stamp_uneven_contact_and_double_impression():
    art = square(160, 0.2, 0.8)
    base = stock(160)
    base.stamp(art, ink="red", rock=0.7, double=0.0, _inch=100.0, _seed=4)
    g = base.numpy()[..., 1]
    # Rocking creates a measurable density difference between opposite halves.
    left = g[40:120, 36:76].mean()
    right = g[40:120, 84:124].mean()
    top = g[36:76, 40:120].mean()
    bot = g[84:124, 40:120].mean()
    assert max(abs(left - right), abs(top - bot)) > 0.04, (left, right, top, bot)

    # Double impression adds a faint shifted mark outside the primary silhouette.
    dbl = stock(160)
    dbl.stamp(art, ink="red", rock=0.7, double=0.5, _inch=100.0, _seed=4)
    outside_diff = np.abs(dbl.numpy()[..., :3] - base.numpy()[..., :3])
    # Mask out interior of the square; check ring outside the primary stamp edge.
    mask = np.ones((160, 160), bool)
    mask[31:129, 31:129] = False
    assert outside_diff[mask].max() > 0.08


@pytest.mark.parametrize("process", ["photocopy", "stamp", "newsprint"])
def test_canvas_anchored_processes_match_across_region_renders(process):
    @dd.program(size=("2in", "2in"))
    def doc(p):
        p.background("#f7f4ee")
        art = p.create_graphics(p.width, p.height)
        art.no_stroke()
        art.fill(0)
        art.rect(p.width * 0.15, p.height * 0.15, p.width * 0.7, p.height * 0.7)
        if process == "photocopy":
            p.photocopy(art, burn=20)
        elif process == "stamp":
            p.stamp(art, rock=0.6, double=0.4)
        else:
            p.newsprint(art, show_through=0.4)

    full = dd.render(doc, density=1.0, facts=False).numpy()
    for reg in ((40.0, 40.0, 100.0, 100.0), (0.0, 0.0, 80.0, 80.0)):
        x, y, w, h = (int(v) for v in reg)
        part = dd.render(doc, density=1.0, region=reg, facts=False).numpy()
        ref = full[y:y + h, x:x + w]
        err = np.abs(part[..., :3] - ref[..., :3]).max()
        assert err < 1e-5, f"{process} {reg}: {err:.6f}"



# ---------------------------------------------------------------------------
# Preview fidelity: a preview must predict the final. Each process prints solids,
# tints in 10% steps, type and a photograph at three densities; the densest render,
# averaged down in linear light, must match each lighter one region by region.

FID_W, FID_H, FID_INCH = 240, 160, 100.0
FID_DENSITIES = (0.5, 1.0, 3.0)
FID_REGIONS = {f"tint {(i + 1) * 10}%": (10 + 22 * i + 3, 11, 14, 26) for i in range(10)}
FID_REGIONS.update({"solid": (13, 51, 94, 26), "type": (120, 48, 110, 32), "photo": (10, 88, 220, 64)})


def _linear(v):
    v = np.clip(v, 0, None)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _average(a, k):
    h, w = a.shape[0] // k, a.shape[1] // k
    return a[:h * k, :w * k].reshape(h, k, w, k, -1).mean((1, 3))


def _fidelity_card(process, stock=None, **kw):
    s = 4
    a = np.zeros((FID_H * s, FID_W * s), np.float32)
    for i in range(10):
        x0 = 10 + 22 * i
        a[8 * s:40 * s, x0 * s:(x0 + 20) * s] = 0.1 * (i + 1)
    a[48 * s:80 * s, 10 * s:110 * s] = 1.0
    tints = dd.Field(a, extent=(0.0, 0.0, float(FID_W), float(FID_H)))

    @dd.program(size=(FID_W, FID_H), inch=FID_INCH)
    def card(p, seed: int = 5):
        if stock:
            p.paper(stock)
            kw["paper"] = stock
        else:
            p.background(255)
        do = getattr(p, process)
        do(tints, **kw)
        do(p.text_field("Ag type", 120, 76, font_size=28, font="serif", weight=700), **kw)
        g = p.create_graphics(p.width, p.height)
        g.image(inputs.photo("pearl-earring", 256), 10, 88, 220, 64, fit="cover")
        do(g, **kw)

    return card


def _fidelity_errors(card, regions):
    """Worst region mean error and mean 4-unit block error, per lighter density."""
    renders = {d: _linear(dd.render(card, density=d, facts=False).numpy()[..., :3]) for d in FID_DENSITIES}
    final = renders[FID_DENSITIES[-1]]
    out = {}
    for d in FID_DENSITIES[:-1]:
        ref = _average(final, round(FID_DENSITIES[-1] / d))
        lo = renders[d]
        errs = {}
        for name in regions:
            x, y, w, h = FID_REGIONS[name]
            sl = (slice(int(y * d), int((y + h) * d)), slice(int(x * d), int((x + w) * d)))
            errs[name] = float(np.abs(lo[sl].mean((0, 1)) - ref[sl].mean((0, 1))).max())
        b = int(4 * d)
        blocks = float(np.abs(_average(lo, b) - _average(ref, b)).mean())
        out[d] = (max(errs.items(), key=lambda kv: kv[1]), blocks)
    return out


def _assert_fidelity(card, regions=tuple(FID_REGIONS), tone=0.01, structure=0.02):
    for d, ((name, err), blocks) in _fidelity_errors(card, regions).items():
        assert err < tone, f"density {d}: {name} mean tone off by {err:.4f}"
        assert blocks < structure, f"density {d}: 4-unit blocks off by {blocks:.4f}"


@pytest.mark.parametrize("process", PROCESSES)
def test_preview_predicts_the_final_for_every_process(process):
    _assert_fidelity(_fidelity_card(process))


@pytest.mark.parametrize("process, screen", [("riso", "halftone"), ("offset_print", "lines"),
                                             ("woodblock", "stochastic")])
def test_preview_predicts_the_final_for_every_screen(process, screen):
    _assert_fidelity(_fidelity_card(process, screen=screen))


def test_preview_predicts_the_final_for_line_art_on_a_solid_screen():
    # A flat mid tint on a solid screen is a coin toss per blob of edge wobble, so only
    # solids, type and photographs are compared.
    _assert_fidelity(_fidelity_card("letterpress", screen="solid"), regions=("tint 100%", "solid", "type"))


_PAPER_FIELDS_DRIFT = pytest.mark.xfail(
    strict=True, reason="the stamp's contact ramp is not yet widened by the relief paper() fields average away "
    "(about 2.5% at 50 pixels per inch)")


@pytest.mark.parametrize("process", [pytest.param(p, marks=_PAPER_FIELDS_DRIFT) if p == "stamp" else p
                                     for p in PROCESSES])
def test_preview_predicts_the_final_on_real_paper(process):
    _assert_fidelity(_fidelity_card(process, stock="cotton_rag"))


def test_inks_printed_one_after_another_do_not_sit_dot_on_dot():
    # Two halftone plates printed in separate calls take each ink's own angle, so
    # their dots cross as on press and the preview's overlap holds at final density.
    @dd.program(size=(120, 80), inch=100.0)
    def card(p, seed: int = 2):
        p.background(255)
        a = dd.Field(np.full((8, 8), 0.5, np.float32), extent=(0.0, 0.0, 120.0, 80.0))
        p.riso(a, ink="pink", screen="halftone", lpi=60, misregister=0)
        p.riso(a, ink="blue", screen="halftone", lpi=60, misregister=0)

    lo = _linear(dd.render(card, density=1.0, facts=False).numpy()[..., :3])
    hi = _average(_linear(dd.render(card, density=8.0, facts=False).numpy()[..., :3]), 8)
    err = np.abs(lo[8:-8, 8:-8].mean((0, 1)) - hi[8:-8, 8:-8].mean((0, 1))).max()
    assert err < 0.01, err


# ---------------------------------------------------------------------------
# Ink on paper: the physics of one plate.

CLEAN = dict(misregister=0, gain=0, tooth=0, absorbency=0, mottle=0, streaks=0, banding=0, pressure=1)


def _flat(v, n=16):
    return dd.Field(np.full((4, 4), v, np.float32), extent=(0.0, 0.0, float(n), float(n)))


def test_opaque_ink_covers_only_its_share_of_the_pixel():
    layer = stock(16)
    layer.offset_print(_flat(0.5), screen="continuous", opacity=1, ink="#000000", strength=1, **CLEAN)
    # Half white paper, half black ink, mixed as light mixes.
    assert abs(_linear(layer.numpy()[8, 8, 0]) - 0.5) < 0.005


def test_ink_film_strength_stays_in_range():
    clear = dd.Layer(16, 16)
    clear.offset_print(_flat(0.5), screen="continuous", opacity=1, ink="#000000", strength=0, **CLEAN)
    assert clear.numpy()[8, 8, 3] == 0, "no film, no ink"
    black = stock(16, "black")
    black.offset_print(_flat(1.0), screen="continuous", opacity=1, ink="#ffffff", strength=3, **CLEAN)
    assert black.numpy()[8, 8, :3].max() <= 1.0 + 1e-5


def test_a_transparent_ink_color_prints_nothing_and_nan_art_is_a_hole():
    layer = stock(16)
    layer.offset_print(_flat(0.5), screen="continuous", ink=(255, 0, 0, 0), **CLEAN)
    assert layer.numpy()[8, 8, :3].min() > 0.999
    layer.offset_print(_flat(np.nan), screen="continuous", ink="#000000", **CLEAN)
    assert layer.numpy()[8, 8, :3].min() > 0.999


def test_empty_art_and_too_many_inks_are_clear_errors():
    with pytest.raises(ValueError, match="empty"):
        dd.Layer(4, 4).offset_print(np.empty((0, 0), dtype=np.float32))
    art = dd.Layer.from_numpy(np.dstack([np.zeros((16, 16, 3)), np.ones((16, 16, 1))]).astype(np.float32))
    with pytest.raises(ValueError, match="at most 6 inks"):
        stock(16).riso(art, ink=["#ffffff"] * 6 + ["#000000"])


def test_screenprint_keeps_pale_tones():
    layer = stock(64)
    layer.screenprint(dd.Layer(64, 64, background="#ffcccc"), _inch=100.0)
    r, g, b = _linear(layer.numpy()[16:48, 16:48, :3]).reshape(-1, 3).mean(0)
    want = _linear(np.array([1.0, 0.8, 0.8]))
    assert abs(g - want[1]) < 0.06 and abs(b - want[2]) < 0.06 and r > 0.9, (r, g, b)


def test_separation_of_a_partly_covered_pixel_mixes_with_the_paper():
    inks = ["#00a3e2", "#e4097f"]
    a = np.zeros((8, 8, 4), np.float32)
    a[..., :3], a[..., 3] = (0.0, 0.012927, 0.438423), 1.0

    def printed(img):
        layer = stock(8)
        layer.offset_print(dd.Layer.from_numpy(img), ink=inks, screen="continuous", opacity=0, strength=1, **CLEAN)
        return _linear(layer.numpy()[4, 4, :3])

    def plates(img):
        layer = stock(8)
        for plate in dd.separate(image=dd.Layer.from_numpy(img), inks=inks):
            layer.offset_print(plate["coverage"], ink=plate["ink"], screen="continuous", opacity=0, strength=1,
                               **CLEAN)
        return _linear(layer.numpy()[4, 4, :3])

    full = printed(a)
    # Printed as a separation, the half-covered pixel is half the print, half paper.
    assert np.abs(printed(a * 0.5) - (0.5 * full + 0.5)).max() < 0.005
    # Plates handed out on their own overlap independently, which two inks cannot make
    # exactly; their coverages are the closest mix in linear light.
    assert np.abs(plates(a * 0.5) - (0.5 * full + 0.5)).mean() < 0.04


def test_screen_auto_halftones_a_photograph_and_keeps_type_solid():
    layer = dd.Layer(128, 128, density=4.0, background="white")
    photo = dd.Layer.from_numpy(inputs.photo("pearl-earring", 128).numpy())
    layer.letterpress(photo, deboss=0, _inch=100.0)
    px = layer.numpy()[..., 1]
    assert ((px > 0.25) & (px < 0.6)).mean() < 0.5, "dots, not a flat gray"
    assert np.std(px) > 0.15
    t = stock(128)
    t.letterpress(square(128), deboss=0, tooth=0, mottle=0, _inch=25.0)
    edge = t.numpy()[40:88, 40:88, 1]
    assert edge.mean() < 0.3, "solid stays solid"


def test_paper_by_name_lays_the_stock_once():
    layer = dd.Layer(96, 96)
    layer.letterpress(square(96), ink="red", paper="cotton_rag", _inch=25.0, _seed=3)
    first = layer.numpy().copy()
    assert first[..., 3].min() > 0.99, "the stock fills the clear layer"
    assert first[:8, :8, :3].mean() > 0.8, "paper around the art"
    layer.letterpress(square(96, 0.6, 0.9), ink="black", paper="cotton_rag", _inch=25.0, _seed=3)
    second = layer.numpy()
    assert np.abs(second[30:40, 30:40] - first[30:40, 30:40]).max() < 1e-6, "the first plate survives"


# ---------------------------------------------------------------------------
# Region renders: every process declares how far it reads, and a region must have
# exactly the pixels of the same area of the full render.

def _region_matches(prog, region, density=2.0, tol=1e-4):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y = region[:2]
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)


def test_every_print_op_declares_its_reach():
    reach = {o["name"]: o["reach"] for o in dd.ops() if o["family"] == "print"}
    assert all(r != "unknown" for r in reach.values()), reach


@pytest.mark.parametrize("process", PROCESSES)
def test_region_render_matches_for_every_process(process):
    @dd.program(size=("2in", "1.5in"))
    def card(p, seed: int = 6):
        p.paper("cotton_rag")
        fields = dd.paper_sheet("cotton_rag", like=p)
        g = p.create_graphics(p.width, p.height)
        g.no_stroke()
        g.fill(0)
        g.circle(p.width * 0.3, p.height * 0.4, p.height * 0.5)
        g.rect(p.width * 0.5, p.height * 0.1, p.width * 0.4, p.height * 0.3)
        kw = {"show_through": 0} if process == "newsprint" else {}
        getattr(p, process)(g, ink="red", paper=fields, **kw)
        photo = p.create_graphics(p.width, p.height)
        photo.image(inputs.photo("pearl-earring", 256), p.width * 0.45, p.height * 0.45, p.width * 0.5,
                    p.height * 0.5)
        getattr(p, process)(photo, ink="black", paper=fields, **kw)
        t = p.text_field("Ag", p.width * 0.1, p.height * 0.9, font_size=p.height * 0.4, font="serif", weight=700)
        getattr(p, process)(t, ink="navy", paper=fields, **kw)

    _region_matches(card, (60.0, 40.0, 50.0, 40.0))
    _region_matches(card, (5.0, 70.0, 40.0, 30.0))
