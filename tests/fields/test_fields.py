import math

import numpy as np
import pytest

import doodla as dd


def grid():
    return dd.Layer(128, 96, density=2)


def test_noise_styles_and_options_stay_in_range():
    g = grid()
    for style in ["fbm", "ridged", "billow", "turbulence"]:
        a = dd.noise(scale=30, style=style, like=g, seed=2).numpy()
        assert a.shape == (192, 256)
        assert -0.05 <= a.min() and a.max() <= 1.05 and a.std() > 0.05, style
    w = dd.noise(scale=30, warp=20, stretch=4, angle="30deg", like=g).numpy()
    assert w.std() > 0.05
    z0 = dd.noise(scale=30, z=0.0, like=g).numpy()
    z1 = dd.noise(scale=30, z=0.01, like=g).numpy()
    assert np.abs(z0 - z1).mean() < 0.02  # small z steps change little: animatable


@pytest.mark.parametrize("kind", ["gradient", "value", "simplex", "cellular"])
def test_tiled_noise_is_seamless(kind):
    f = dd.noise(scale=20, kind=kind, tile=True, extent=(100, 80), density=2)
    assert dd.seam_error(f) < 1.6
    assert dd.seam_error(dd.noise(scale=20, kind=kind, extent=(100, 80), density=2)) > 2


def test_cells_measures():
    g = grid()
    for m in ["edge", "center", "id", "crackle"]:
        a = dd.cells(scale=20, measure=m, like=g).numpy()
        assert 0 <= a.min() and a.max() <= 1 and a.std() > 0.05, m
    assert dd.seam_error(dd.cells(scale=16, tile=True, like=g)) < 1.6


def test_ramps_and_patterns():
    g = grid()
    lin = dd.ramp(like=g).numpy()
    assert lin[0, 0] < 0.01 and lin[0, -1] > 0.99
    rad = dd.ramp("radial", like=g).numpy()
    assert rad[96, 128] < 0.02 and rad[0, 0] > 0.98
    for kind in ["stripes", "dots", "grid", "checkers", "waves", "rings", "spiral"]:
        a = dd.pattern(kind, spacing=12, like=g).numpy()
        assert a.min() < 0.05 and a.max() > 0.95, kind
    # Stripes cover about half the area with thickness 0.5.
    assert abs(dd.pattern("stripes", spacing=10, like=g).numpy().mean() - 0.5) < 0.03


def test_field_math_and_operators():
    g = grid()
    a = dd.ramp(like=g)
    b = dd.ramp(angle=math.pi / 2, like=g)
    s = a + b
    assert np.allclose(s.numpy(), a.numpy() + b.numpy(), atol=1e-6)
    assert np.allclose((1 - a).numpy(), a.invert().numpy(), atol=1e-6)
    assert np.allclose((a * 0.5).numpy(), a.numpy() * 0.5)
    assert np.allclose((a ** 2).numpy(), a.numpy() ** 2, atol=1e-6)
    assert np.allclose(abs(-a).numpy(), a.numpy())
    t = a.threshold(0.5).numpy()
    assert set(np.unique(t)) <= {0.0, 1.0}
    r = a.remap(10, 20).numpy()
    assert abs(r.min() - 10) < 1e-3 and abs(r.max() - 20) < 1e-3
    c = a.curve([(0, 0), (0.5, 0.9), (1, 1)])
    assert c.numpy().mean() > a.numpy().mean()
    lv = a.levels(black=0.2, white=0.8).numpy()
    assert lv.min() == 0 and lv.max() == 1
    bl = dd.pattern("checkers", spacing=8, like=g).blur(3).numpy()
    assert 0.3 < bl[40:50, 40:50].mean() < 0.7 and bl.std() < 0.2
    sh = dd.noise(scale=20, like=g).sharpen(2, 1).numpy()
    assert sh.std() > dd.noise(scale=20, like=g).numpy().std()
    m = a.mix(b, 0.25)
    assert np.allclose(m.numpy(), a.numpy() * 0.75 + b.numpy() * 0.25, atol=1e-5)
    assert a.normalize().min_max() == (0.0, 1.0)
    assert a.smoothstep(0.4, 0.6).numpy()[0, 0] == 0.0
    assert np.isclose(a.slope().numpy()[50, 50], 1 / 128, rtol=0.05)
    assert a.apply(np.sqrt).numpy()[0, -1] == pytest.approx(np.sqrt(a.numpy()[0, -1]))


def test_fields_of_different_grids_combine():
    a = dd.ramp(extent=(100, 100), density=1)
    b = dd.ramp(extent=(100, 100), density=3)
    assert (a + b).size == (100, 100)
    assert (b + a).size == (300, 300)


def test_colorize_and_layer_channel():
    g = grid()
    layer = dd.ramp(like=g).colorize(["black", "#ff0000"])
    px = layer.numpy()
    assert px.shape == (192, 256, 4)
    assert px[0, 0, 0] < 0.02 and px[0, -1, 0] > 0.98 and px[0, -1, 1] < 0.02
    lum = layer.field("luminance").numpy()
    assert lum[0, -1] == pytest.approx(0.2126, abs=0.01)
    assert layer.field("alpha").numpy().min() == 1.0


def test_field_from_function():
    f = dd.field_from_function(lambda x, y: x / 100, extent=(100, 50), density=2)
    assert f.size == (200, 100)
    assert f.numpy()[0, 0] == pytest.approx(0.0025)
    g = dd.field_from_function(lambda x, y: 0.5, extent=(10, 10), resolution=(4, 4))
    assert g.size == (4, 4)


def test_distance_from_layer_shape_and_polyline():
    a = np.zeros((100, 100, 4), np.float32)
    a[40:60, 40:60] = 1
    layer = dd.Layer.from_numpy(a)
    d = dd.distance(layer).numpy()
    assert d[50, 50] == 0 and d[50, 70] == pytest.approx(10.5, abs=0.3)
    s = dd.distance(layer, signed=True).numpy()
    assert s[50, 50] == pytest.approx(-9.5, abs=0.5)
    sq = np.array([(40, 40), (60, 40), (60, 60), (40, 60)], np.float32)
    p = dd.distance(sq, signed=True, closed=True, extent=(100, 100)).numpy()
    assert p[50, 50] == pytest.approx(-9.5, abs=1e-3)
    assert p[50, 70] == pytest.approx(10.5, abs=1e-3)
    line = dd.distance([(0, 10), (100, 10)], extent=(100, 100)).numpy()
    assert line[60, 30] == pytest.approx(50.5, abs=1e-3)


def test_flows_streamlines_and_warp():
    g = grid()
    flow = dd.curl_flow(scale=60, like=g)
    assert type(flow).__name__ == "Flow"
    lines = flow.streamlines(spacing=6)
    assert len(lines) > 20 and all(l.shape[1] == 2 for l in lines)
    turned = dd.ramp(like=g).gradient().rotate("90deg")
    x, y = turned.fields()
    assert abs(x.numpy()[40, 40]) < 1e-6 and y.numpy()[40, 40] > 0
    drift = flow.add(dd.direction_flow(angle=0, like=g), weight=0.5).normalize()
    assert np.allclose(drift.magnitude().numpy(), 1, atol=1e-4)
    warped = dd.pattern("stripes", spacing=10, like=g).warp(flow, distance=8)
    assert warped.size == (256, 192)
    tr = flow.trace([(20, 20), (60, 40)], length=30, step=1)
    assert len(tr) == 2 and len(tr[0]) > 10


def test_contours_are_closed_rings():
    g = dd.Layer(100, 100)
    f = dd.ramp("radial", like=g, radius=50)
    levels = f.contours([0.2, 0.4, 0.6])
    assert [c["level"] for c in levels] == [0.2, 0.4, 0.6]
    for c in levels:
        assert len(c["lines"]) == 1
        line = c["lines"][0]
        r = np.hypot(line[:, 0] - 50, line[:, 1] - 50)
        assert np.allclose(r, c["level"] * 50, atol=0.3)
        assert np.allclose(line[0], line[-1])


def test_structure_helpers():
    rect = [(10, 10), (190, 10), (190, 90), (10, 90)]
    b = dd.along_path(rect, spacing=20)
    assert b["corners"].shape == (4, 6)
    assert len(b["transforms"]) == 9 + 4 + 9 + 4
    leaf = np.array([(0, 0), (5, -3), (10, 0), (5, 3), (0, 0)], np.float32)
    copies = dd.place(leaf, b["transforms"])
    assert len(copies) == len(b["transforms"])
    k = dd.symmetry("kaleidoscope", n=6, center=(50, 50))["transforms"]
    assert k.shape == (12, 6)
    for g in ["p1", "p2", "pm", "pg", "cm", "pmm", "pmg", "pgg", "cmm", "p4", "p4m", "p4g", "p3", "p3m1",
              "p31m", "p6", "p6m", "p1_frieze", "p11g", "p1m1", "p2_frieze", "p2mg", "p11m", "p2mm"]:
        t = dd.symmetry(g, cell=40, region=(0, 0, 200, 200),
                        center=(0, 100 if "frieze" in g or g.startswith("p1") else 0))["transforms"]
        assert t.shape[1] == 6 and len(t) > 1, g
    with pytest.raises(TypeError, match="region"):
        dd.symmetry("p4m")


def test_scatter_packing_and_cells():
    g = grid()
    for kind in ["poisson", "jitter", "grid", "hex", "sunflower", "random"]:
        pts = dd.scatter(kind, spacing=8, like=g)
        assert pts.shape[1] == 3 and len(pts) > 20, kind
    dens = dd.ramp(like=g)
    pts = dd.scatter(spacing=4, density_field=dens)  # grid comes from the density field
    left = (pts[:, 0] < 32).sum()
    right = (pts[:, 0] > 96).sum()
    assert right > 3 * left
    circles = dd.pack_circles(min_radius=2, max_radius=15, like=g)
    assert len(circles) > 30
    cells = dd.voronoi(pts[:50], like=g, relax=2)
    assert len(cells) == 50
    tris = dd.delaunay(pts[:50])
    assert all(t.shape == (3, 2) for t in tris)


def test_field_seamless():
    f = dd.noise(scale=15, extent=(100, 100))
    assert dd.seam_error(f) > 2
    assert dd.seam_error(f.seamless()) < 1.6


def test_help_lists_family():
    dd.help("field_remap")
    assert callable(dd.Field.remap) and callable(dd.Field.colorize)


def test_along_path_border_helpers():
    rect = [(20, 20), (180, 20), (180, 180), (20, 180)]
    scale_f = dd.ramp(like=dd.Layer(200, 200)).remap(0.5, 1.5)
    b = dd.along_path(
        rect,
        spacing=20,
        offset=10,
        corner_margin=20,
        corner_mode="miter",
        corner_scale=1.2,
        alternate="flip_y",
        mirror_sides=True,
        scale=scale_f,
        taper=0.6,
    )
    assert set(b.keys()) == {"transforms", "corners", "even", "odd"}
    assert len(b["corners"]) == 4
    assert len(b["even"]) + len(b["odd"]) == len(b["transforms"])
    # Inset rect is [30, 170]^2 (side 140); minus 2*20 margin = 100 -> 5 motifs/side = 20 total.
    assert len(b["transforms"]) == 20
    # Field-driven scale increases from left side (x=30) to right side (x=170).
    left_scale = np.hypot(b["transforms"][17, 0], b["transforms"][17, 1])
    right_scale = np.hypot(b["transforms"][7, 0], b["transforms"][7, 1])
    assert right_scale > left_scale * 1.4
    # place() accepts the full dict with alt and corner motifs.
    motif = [(-4, 0), (4, 0)]
    alt = [(0, -3), (0, 3)]
    corner = [(0, 0), (10, 0), (10, 10)]
    lines = dd.place(motif, b, alt=alt, corner=corner)
    assert len(lines) == 24


def _assert_region_matches(fn, region=(40, 30, 80, 60), tol=1.0 / 255.0):
    prog = dd.program(size=(160, 160))(fn)
    full = dd.render(prog, density=1.0, seed=7, facts=False).numpy()
    part = dd.render(prog, density=1.0, seed=7, region=region, facts=False).numpy()
    x, y, w, h = region
    crop = full[y : y + h, x : x + w]
    assert part.shape == crop.shape
    diff = np.abs(part - crop).max()
    assert diff <= tol, f"region render differed from full render by {diff}"


def test_region_render_matches_full_fields():
    def show(make_field):
        def prog(p):
            dd._native.composite(p, make_field().colorize(["#000", "#fff"]))

        return prog

    # Default center/radius ramps and patterns must anchor to the full canvas.
    _assert_region_matches(show(lambda: dd.ramp("radial")))
    _assert_region_matches(show(lambda: dd.ramp("linear", angle="30deg")))
    _assert_region_matches(show(lambda: dd.pattern("rings", spacing=16)))
    _assert_region_matches(show(lambda: dd.pattern("spiral", spacing=16, arms=3)))
    # Tiled generators must compute their period over the full canvas.
    _assert_region_matches(show(lambda: dd.noise(scale=32, tile=True)))
    _assert_region_matches(show(lambda: dd.noise(scale=32, kind="simplex", z=0.4, tile=True)))
    _assert_region_matches(show(lambda: dd.cells(scale=32, tile=True)))
    _assert_region_matches(
        show(lambda: dd.ramp("radial").warp(dd.curl_flow(scale=40, tile=True), distance=12)),
        tol=2.0 / 255.0,
    )


def test_region_render_matches_full_structures():
    # scatter, pack_circles, voronoi, and symmetry default to the full document canvas.
    def draw_scatter(p):
        pts = dd.scatter("poisson", spacing=14)
        p.no_stroke()
        p.fill("#111")
        for x, y, _ in pts:
            p.circle(x, y, 4.0)

    def draw_pack(p):
        circles = dd.pack_circles(min_radius=4, max_radius=16, padding=2)
        p.no_stroke()
        p.fill("#222")
        for x, y, r in circles:
            p.circle(x, y, r)

    def draw_voronoi(p):
        pts = dd.scatter("jitter", spacing=28)
        cells = dd.voronoi(pts, relax=1)
        p.no_fill()
        p.stroke("#111")
        p.stroke_weight(1.5)
        for poly in cells:
            p.begin_shape()
            for x, y in poly:
                p.vertex(x, y)
            p.end_shape(dd.CLOSE)

    def draw_symmetry(p):
        mats = dd.symmetry("p4m", cell=40)
        motif = dd.place([(0, 0), (14, 4), (6, 12)], mats)
        p.no_fill()
        p.stroke("#111")
        p.stroke_weight(1.5)
        for line in motif:
            p.begin_shape()
            for x, y in line:
                p.vertex(x, y)
            p.end_shape()

    for fn in (draw_scatter, draw_pack, draw_voronoi, draw_symmetry):
        _assert_region_matches(fn)




def test_power_of_negative_and_zero_values():
    f = dd.Field(np.array([[-2.0, 0.0, 4.0]], np.float32), extent=(0, 0, 3, 1))
    assert np.allclose((f ** 2).numpy(), [[4, 0, 16]])
    assert np.allclose((f ** -1).numpy(), [[-0.5, 0, 0.25]])
    assert np.allclose((f ** 0.5).numpy(), [[-np.sqrt(2), 0, 2]])


def test_colorize_keeps_the_extent_of_an_anisotropic_field():
    f = dd.field_from_function(lambda x, y: y / 20, extent=(10, 20), resolution=(5, 5))
    layer = f.colorize(["black", "white"], space="srgb")
    assert tuple(layer.extent) == (0, 0, 10, 20)
    px = layer.numpy()
    # Brightness follows y down the whole height.
    assert px[0, 0, 0] < 0.2 and px[-1, 0, 0] > 0.8


def test_patterns_finer_than_a_pixel_average_out():
    for y in (0, 0.25, 0.4):
        f = dd.pattern("stripes", spacing=0.5, center=(0, y), extent=(4, 4))
        assert np.allclose(f.numpy(), 0.5, atol=1e-6)
    # Coarse patterns are untouched: crisp 0 and 1 between the edges.
    f = dd.pattern("stripes", spacing=8, center=(0, 0), extent=(16, 16)).numpy()
    assert f.min() == 0 and f.max() == 1


def test_field_sources_lend_their_grid_wherever_they_are():
    from doodla import _native

    layer = dd.Layer(4, 4)
    _native.set_origin(layer, 7, 8)
    src = dd.field_from_function(lambda x, y: (x - 7) / 4, like=layer)
    d = dd.distance(src)
    assert tuple(d.extent) == (7, 8, 4, 4)
    tall = dd.field_from_function(lambda x, y: y / 20, extent=(10, 20), resolution=(5, 20))
    d = dd.distance(tall)
    assert tuple(d.extent) == (0, 0, 10, 20) and d.height == 20
