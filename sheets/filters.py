"""Showcase sheet for the filters family.

Each family of filters as a row on a photograph and on a shapes-and-type layer,
then close-ups: bokeh, depth of field from a ramp, film grain at high density,
curves and a lookup table, tone mapping, and the alpha operations on a
checkerboard.
"""

from __future__ import annotations

import numpy as np

from _common import dd, inputs, grid

TITLE = "filters"

PX = 320

#: Arguments sweeps and benchmarks use where the defaults are not representative.
ARGS = {
    "gradient_map": {"colors": ["#0b1d51", "#7a2a6e", "#e2406c", "#ffd166"]},
    "convolve": {"kernel": [[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], "bias": 0.5},
    "match_color": {"palette": ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]},
}

#: Standard inputs for sweeps and benchmarks.
INPUTS = {name: "shapes" for name in (
    "grow", "shrink", "feather", "threshold_alpha", "invert_alpha", "defringe", "fill_transparent",
    "alpha_from_luminance", "dilate", "erode", "opening", "closing",
)}

#: Benchmark targets at 1024 x 1024 in milliseconds (point operations 5, Gaussian 15,
#: lens and surface blur 150, variable blur 100).
TARGETS = {
    **{n: 5.0 for n in (
        "levels", "curves", "exposure", "brightness_contrast", "hue_saturation", "vibrance", "color_balance",
        "temperature", "channel_mixer", "black_and_white", "invert", "threshold", "posterize", "sepia",
        "duotone", "tritone", "gradient_map", "selective_color", "lut", "tone_map", "invert_alpha",
        "threshold_alpha", "alpha_from_luminance",
    )},
    "blur": 15.0,
    "lens_blur": 150.0,
    "surface_blur": 150.0,
    "denoise": 150.0,
    "median": 150.0,
    "remove_dust": 150.0,
    "smart_sharpen": 150.0,
    "spin_blur": 150.0,
    "zoom_blur": 150.0,
    "motion_blur": 150.0,
    "match_color": 30.0,
}


def film_cube(n: int = 17) -> str:
    """A small film-look lookup table (teal shadows, warm highlights, soft roll-off),
    generated here so the sheet needs no files."""
    lines = ["TITLE \"sheet film look\"", f"LUT_3D_SIZE {n}"]
    t = np.linspace(0, 1, n)
    for b in t:
        for g in t:
            for r in t:
                c = np.array([r, g, b])
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                c = lum + (c - lum) * 0.85
                c = c + (1 - lum) ** 2 * np.array([-0.05, 0.02, 0.06]) + lum**2 * np.array([0.06, 0.02, -0.06])
                c = 0.04 + 0.92 * (3 * c**2 - 2 * c**3) * 0.6 + 0.4 * 0.92 * c
                c = np.clip(c, 0, 1)
                lines.append(f"{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}")
    return "\n".join(lines) + "\n"


def identity_cube(n: int = 17) -> str:
    """A lookup table that changes nothing: the lut sweep then shows the built-in
    looks on their own, and the benchmark still times a full 3D lookup."""
    t = np.linspace(0, 1, n)
    rows = [f"{r:.6f} {g:.6f} {b:.6f}" for b in t for g in t for r in t]
    return f"LUT_3D_SIZE {n}\n" + "\n".join(rows) + "\n"


ARGS["lut"] = {"cube": identity_cube()}


def night_lights(px: int, doc: float = 1000.0) -> dd.Layer:
    """Point lights on a dark street: the classic bokeh subject."""
    rng = np.random.default_rng(4)
    y = (np.arange(px, dtype=np.float32) / px)[:, None]
    img = np.zeros((px, px, 3), np.float32)
    img[:] = np.array([0.04, 0.05, 0.09], np.float32) + (1.0 - y[..., None]) * np.array([0.03, 0.03, 0.07], np.float32)
    cols = np.array([[1.0, 0.75, 0.35], [1.0, 0.45, 0.25], [0.5, 0.8, 1.0], [1.0, 0.9, 0.7], [0.9, 0.4, 0.8]], np.float32)

    def add_dot(cx: float, cy: float, rad: float, c: np.ndarray) -> None:
        r_px = max(1, int(np.ceil(rad * px)) + 1)
        x0 = max(0, int(cx * px) - r_px)
        x1 = min(px, int(cx * px) + r_px + 1)
        y0 = max(0, int(cy * px) - r_px)
        y1 = min(px, int(cy * px) + r_px + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy = (np.arange(y0, y1, dtype=np.float32) / px)[:, None]
        xx = (np.arange(x0, x1, dtype=np.float32) / px)[None, :]
        d = np.hypot(xx - cx, yy - cy)
        img[y0:y1, x0:x1] += c * np.clip(1.0 - d / rad, 0.0, 1.0)[..., None] ** 0.5

    for _ in range(70):
        cx, cy = float(rng.random()), float(0.15 + 0.7 * rng.random())
        rad = float(0.002 + 0.004 * rng.random())
        c = cols[rng.integers(len(cols))] * float(1.2 + 1.8 * rng.random())
        add_dot(cx, cy, rad, c)
    # A string of fairy lights.
    fairy = 2.0 * np.array([1.0, 0.85, 0.5], np.float32)
    for i in range(24):
        t = i / 23
        add_dot(0.08 + 0.84 * t, 0.78 - 0.12 * float(np.sin(t * np.pi)), 0.004, fairy)
    a = np.ones((px, px, 4), np.float32)
    a[..., :3] = np.clip(img, 0, 1)
    return dd.Layer.from_numpy(a, density=px / doc)


INPUTS["lens_blur"] = night_lights


def ink_on_paper(px: int, doc: float = 1000.0) -> dd.Layer:
    """Dark ink lettering on warm paper, opaque: the input for alpha_from_luminance."""
    base = inputs.shapes(px, doc).numpy()
    a = base[..., 3:4]
    gray = (0.2126 * base[..., 0] + 0.7152 * base[..., 1] + 0.0722 * base[..., 2])[..., None]
    ink = np.array([0.10, 0.09, 0.16], np.float32)
    paper = np.array([0.96, 0.93, 0.86], np.float32)
    tone = np.clip(a * (1.1 - gray), 0, 1)
    out = np.ones((px, px, 4), np.float32)
    out[..., :3] = paper * (1 - tone) + ink * tone
    return dd.Layer.from_numpy(out, density=px / doc)


def fringed(px: int, doc: float = 1000.0) -> dd.Layer:
    """Shapes whose edges were cut from a bright green screen: a pixel or two of green
    spill all around the outlines."""
    l = inputs.shapes(px, doc).numpy()
    a = l[..., 3]
    gy, gx = np.gradient(a)
    edge = np.clip(np.hypot(gx, gy) * 2.5, 0, 1)[..., None]
    green = np.array([0.1, 0.95, 0.2], np.float32)
    l[..., :3] = l[..., :3] * (1 - 0.85 * edge) + green * 0.85 * edge
    return dd.Layer.from_numpy(l, density=px / doc)


def run(base: dd.Layer, op: str, **kw) -> dd.Layer:
    out = base.copy()
    getattr(out, op)(**kw)
    return out


def chain(base: dd.Layer, *steps) -> dd.Layer:
    out = base.copy()
    for op, kw in steps:
        getattr(out, op)(**kw)
    return out


def sheet():
    photo = inputs.photo("pearl-earring", PX)
    earth = inputs.photo("blue-marble", PX)
    shapes = inputs.shapes(PX)
    scene = inputs.scene(PX)
    rows: list[tuple[str, list[tuple[str, object]]]] = []

    def row(name, items):
        rows.append((name, items))

    blurs = [
        ("blur", dict(radius=8)),
        ("box_blur", dict(radius=10, passes=1)),
        ("motion_blur", dict(distance=60, angle=0.35)),
        ("spin_blur", dict(angle=0.35)),
        ("zoom_blur", dict(strength=0.3)),
        ("lens_blur", dict(radius=14, blades=6)),
    ]
    row("blur", [("photo", photo)] + [(op, run(photo, op, **kw)) for op, kw in blurs])
    row("", [("shapes", shapes)] + [(op, run(shapes, op, **kw)) for op, kw in blurs])

    noisy = chain(photo, ("add_noise", dict(strength=0.07, seed=2)))
    dusty = chain(earth, ("dust", dict(density=30, size=3, scratches=4, seed=5)))
    row("smoothing", [
        ("noisy input", noisy),
        ("denoise", run(noisy, "denoise", strength=0.6)),
        ("median r=3", run(noisy, "median", radius=3)),
        ("surface_blur", run(photo, "surface_blur", radius=14, threshold=0.12)),
        ("dusty input", dusty),
        ("remove_dust", run(dusty, "remove_dust", radius=6, threshold=0.06)),
        ("median (paint)", run(scene, "median", radius=30)),
    ])

    soft = chain(photo, ("blur", dict(radius=2.5)))
    row("sharpen", [
        ("soft input", soft),
        ("sharpen", run(soft, "sharpen", strength=2.5, radius=3)),
        ("smart_sharpen", run(soft, "smart_sharpen", radius=6, iterations=8)),
        ("clarity +1", run(photo, "clarity", strength=1.0, radius=30)),
        ("clarity -1 (glow)", run(photo, "clarity", strength=-1.0, radius=30)),
        ("high_pass", run(photo, "high_pass", radius=6)),
        ("sharpen shapes", run(chain(shapes, ("blur", dict(radius=4))), "sharpen", strength=3, radius=6)),
    ])

    row("noise", [
        ("grain", run(photo, "grain", strength=0.5, size=2.5, seed=1)),
        ("color grain", run(photo, "grain", strength=0.5, size=2.5, chroma=1.0, seed=1)),
        ("add_noise", run(photo, "add_noise", strength=0.08, seed=1)),
        ("salt_and_pepper", run(photo, "salt_and_pepper", density=0.03, seed=1)),
        ("dust (white)", run(earth, "dust", density=20, size=3, seed=3)),
        ("dust (black)", run(scene, "dust", density=20, size=3, color="#141018", seed=3)),
        ("grain on shapes", run(shapes, "grain", strength=0.9, size=3, seed=1)),
    ])

    tone = [
        ("levels", dict(black=0.12, white=0.85, gamma=1.3)),
        ("curves", dict(points=[(0, 0.04), (0.25, 0.16), (0.75, 0.88), (1, 0.97)])),
        ("exposure +1", dict(stops=1)),
        ("brightness_contrast", dict(brightness=0.15, contrast=0.45)),
        ("hue_saturation", dict(hue=-1.3, saturation=0.3, colors="blues")),
        ("vibrance", dict(strength=1.0)),
        ("color_balance", dict(shadows=(-0.35, 0.0, 0.35), highlights=(0.35, 0.1, -0.3))),
        ("temperature warm", dict(warmth=0.7)),
        ("temperature cool", dict(warmth=-0.7)),
        ("channel_mixer", dict(red=(0.1, 0.3, 0.6), green=(0.2, 0.7, 0.1), blue=(0.7, 0.2, 0.1))),
        ("black_and_white", dict(reds=0.5, blues=-0.6)),
        ("selective_color", dict(colors="yellows", cyan=0.6, yellow=-0.4, relative=False)),
        ("invert", {}),
        ("threshold", dict(level=0.4, softness=0.08)),
        ("posterize", dict(levels=5)),
        ("sepia", {}),
        ("duotone", {}),
        ("tritone", {}),
        ("gradient_map", ARGS["gradient_map"]),
        ("match_color", dict(reference=earth)),
        ("match_color palette", ARGS["match_color"]),
    ]

    def tone_cells(base):
        out = []
        for label, kw in tone:
            op = label.split(" ")[0]
            src = chain(base, ("surface_blur", dict(radius=10, threshold=0.08))) if op == "posterize" else base
            out.append((label, run(src, op, **kw)))
        return out

    cells = tone_cells(photo)
    for i in range(0, len(cells), 7):
        row("color and tone" if i == 0 else "", cells[i : i + 7])
    sc = tone_cells(shapes)
    row("", sc[:7])

    # Close-ups.
    lights = night_lights(PX)
    rx = np.linspace(0, 1, PX, dtype=np.float32)
    ramp = np.repeat(np.abs(rx[:, None] - 0.62)[:, :1], PX, 1) * 80.0
    ramp_field = dd.Field(ramp, extent=photo.extent)
    row("bokeh and focus", [
        ("night lights", lights),
        ("lens_blur round", run(lights, "lens_blur", radius=28)),
        ("6 blades, curved", run(lights, "lens_blur", radius=28, blades=6, curvature=0.45, rotation=0.2)),
        ("cat's-eye", run(lights, "lens_blur", radius=28, cats_eye=0.8)),
        ("radius field (0 at 62%)", dd.Field(ramp / 50.0, extent=photo.extent)),
        ("blur(radius=field)", run(scene, "blur", radius=ramp_field)),
        ("lens_blur(radius=field)", run(scene, "lens_blur", radius=ramp_field)),
    ])

    # Grain at high density: the same document crop at 4x the pixels.
    big = inputs.photo("pearl-earring", PX * 4)
    crop = big.numpy()[PX * 1 : PX * 2, PX * 1 : PX * 2]
    crop_layer = dd.Layer.from_numpy(crop, density=big.density)
    low = inputs.photo("pearl-earring", PX).numpy()[PX // 4 : PX // 2, PX // 4 : PX // 2]
    low_layer = dd.Layer.from_numpy(low, density=photo.density)
    row("grain close-up", [
        ("4x density, no grain", crop_layer),
        ("fine grain", run(crop_layer, "grain", strength=0.4, size=1.0, seed=1)),
        ("coarse grain", run(crop_layer, "grain", strength=0.4, size=3.0, seed=1)),
        ("color grain", run(crop_layer, "grain", strength=0.4, size=2.0, chroma=1.0, seed=1)),
        ("shadow-heavy", run(crop_layer, "grain", strength=0.5, size=2.0, shadows=1.5, highlights=0.1, seed=1)),
        ("same doc, 1x density", run(low_layer, "grain", strength=0.4, size=2.0, seed=1)),
        ("same doc, 4x density", run(crop_layer, "grain", strength=0.4, size=2.0, seed=1)),
    ])

    cube = film_cube()
    grads = inputs.gradients(PX)
    hdr = chain(scene, ("exposure", dict(stops=2.5)))
    row("curves, LUT, HDR", [
        ("S curve", run(grads, "curves", points=[(0, 0), (0.3, 0.2), (0.7, 0.82), (1, 1)])),
        ("cross-process", run(photo, "curves", red=[(0, 0.08), (0.5, 0.58), (1, 1)], blue=[(0, 0.2), (0.6, 0.5), (1, 0.8)])),
        ("faded", run(photo, "curves", points=[(0, 0.12), (0.5, 0.52), (1, 0.92)])),
        ("lut (film look)", run(photo, "lut", cube=cube)),
        ("+2.5 stops, clipped", run(hdr, "tone_map", method="clip")),
        ("tone_map soft", run(hdr, "tone_map", method="soft", white=8)),
        ("tone_map filmic", run(hdr, "tone_map", white=8)),
    ])

    looks = ["warm_film", "cool", "faded", "bleach_bypass", "cross_process", "teal_orange"]
    row("built-in looks", [("photo", photo)] + [(lk, run(photo, "lut", look=lk)) for lk in looks])

    ink = ink_on_paper(PX)
    fr = fringed(PX)
    row("alpha", [
        ("shapes", shapes),
        ("grow", run(shapes, "grow", distance=14)),
        ("shrink", run(shapes, "shrink", distance=3)),
        ("feather", run(shapes, "feather", radius=10)),
        ("threshold_alpha", run(shapes, "threshold_alpha", level=0.3)),
        ("invert_alpha", run(shapes, "invert_alpha", color="#1b1b3a")),
        ("fill_transparent", run(shapes, "fill_transparent")),
    ])
    row("", [
        ("ink on paper", ink),
        ("alpha_from_luminance", chain(ink, ("levels", dict(white=0.88)), ("alpha_from_luminance", dict(invert=True)))),
        ("green fringe", fr),
        ("defringe", run(fr, "defringe", width=3)),
        ("bleed 20", run(shapes, "fill_transparent", distance=20)),
        ("grow + feather", chain(shapes, ("grow", dict(distance=20)), ("feather", dict(radius=8)))),
        ("sticker", chain(shapes, ("grow", dict(distance=16)), ("threshold_alpha", {}))),
    ])

    row("convolve and morphology", [
        ("emboss", run(photo, "convolve", **ARGS["convolve"])),
        ("edges", run(photo, "convolve", kernel=[[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], divisor=1)),
        ("dilate", run(shapes, "dilate", radius=8)),
        ("erode", run(shapes, "erode", radius=5)),
        ("opening", run(scene, "opening", radius=6)),
        ("closing", run(scene, "closing", radius=6)),
        ("square dilate", run(scene, "dilate", radius=6, shape="square")),
    ])

    cols = 7
    cells, labels, names = [], [], []
    for name, items in rows:
        items = items + [(None, None)] * (cols - len(items))
        for lab, c in items:
            cells.append(c)
            labels.append(lab or "")
        names.append(name)
    return grid(cells, labels, cols=cols, cell=PX, title=TITLE, row_labels=names,
                notes="Every filter, on a photograph and on shapes and type over transparency.")
