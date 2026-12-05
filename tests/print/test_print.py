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
    fields = rough.paper("rough", _inch=25.0, _seed=1)
    art = square(128, 0.0, 1.0)
    smooth.letterpress(art, paper=smooth.paper("hot_press", _inch=25.0, _seed=1), _inch=25.0)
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
    layer.halftone(lpi=12, paper="white", _inch=100.0)
    px = layer.numpy()[..., 0]
    lin = lambda v: np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)  # noqa: E731
    assert abs(lin(px).mean() - lin(0.6)) < 0.04
    assert ((px > 0.25) & (px < 0.8)).mean() < 0.4, "dots, not a flat gray"


def test_unknown_ink_suggests_a_name():
    with pytest.raises(ValueError, match="ink"):
        stock(16).riso(square(16), ink="pnik")


@dd.program(size=("2in", "1.5in"))
def two_color(p, seed: int = 3):
    fields = p.paper("recycled")
    a = p.create_graphics(p.width, p.height)
    a.no_stroke()
    a.fill(0)
    a.circle(p.width * 0.4, p.height * 0.5, p.height * 0.7)
    p.riso(a, ink="pink", paper=fields)
    t = p.text_field("Aa", p.width * 0.35, p.height * 0.8, size=p.height * 0.6, font="serif", weight=700)
    p.letterpress(t, ink="navy", paper=fields)


def test_region_render_matches_the_full_render():
    full = dd.render(two_color, density=2.0, facts=False).numpy()
    x, y, w, h = 40.0, 30.0, 50.0, 40.0
    part = dd.render(two_color, density=2.0, region=(x, y, w, h), facts=False).numpy()
    ref = full[int(y * 2):int((y + h) * 2), int(x * 2):int((x + w) * 2)]
    assert part.shape == ref.shape
    assert np.abs(part - ref).mean() < 0.01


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
    fields = p.paper("cotton_rag")
    g = p.create_graphics(p.width, p.height)
    g.image(inputs.photo("pearl-earring", 256), 0, 0, p.width, p.width)
    getattr(p, process)(g, paper=fields)
    t = p.text_field("Ag", p.width * 0.55, p.height * 0.8, size=p.height * 0.5, font="serif", weight=700)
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
            layer.halftone(lpi=20, screen=screen, ink="#000000", paper="#ffffff", _inch=100.0, _seed=3)
            actual = 1.0 - lin(layer.numpy()[..., 0]).mean()
            assert abs(actual - expected) < 0.005, f"{screen} tone {expected:.4f} -> {actual:.4f}"

    # Explicit dot gain shifts a 50% screen tone by +gain.
    a = np.ones((160, 160, 4), np.float32)
    a[..., :3] = 0.7353569  # linear 0.5
    layer = dd.Layer.from_numpy(a)
    layer.halftone(lpi=20, gain=0.15, ink="#000000", paper="#ffffff", _inch=100.0, _seed=3)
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
        fields = layer.paper(stock_name, _inch=100.0, _seed=2)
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
        # Ignore blur margin along the region cut boundary.
        err = np.abs(part[10:-10, 10:-10, :3] - ref[10:-10, 10:-10, :3]).mean()
        assert err < 0.002, f"{process} {reg}: {err:.5f}"

