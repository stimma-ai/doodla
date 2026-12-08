"""Regression tests for fluid visual quality: anti-aliased edges, marbled pours,
glossy enamel bead geometry/lighting, and organic angled splatters.
"""

import numpy as np

import doodla as dd


def test_antialiased_fluid_edges_on_strokes_and_filled_text():
    """Curved brush strokes and filled text have smooth fractional edge coverage."""
    layer = dd.Layer(300, 300, density=1, background=30)
    f = dd.fluid(like=layer, absorbency=0, roughness=0.05)
    t = np.linspace(0.0, 1.0, 48)
    curve = np.stack([40 + 220 * t, 90 + 26 * np.sin(t * np.pi * 1.5)], 1)
    f.brush(curve, tip_width=28, load=0.85, liquid="enamel", color="#edae49")
    word = dd.text_field(
        "O", like=layer, x=150, y=215, align="center", valign="center", font_size=110, font="display", weight=800
    )
    f.fill(word, depth="1.2mm", liquid="resin", color="#d99a1e", opacity=0.7, pigment=0.6)
    f.run(1)
    layer.draw_fluid(f, relief=1.2)
    out = dd.fluid_film(f, like=layer)
    cov = np.asarray(out["coverage"].numpy())

    interior = cov > 0.5
    # Count boundary pixels (interior pixels touching exterior).
    nbr = (
        np.roll(interior, 1, 0)
        & np.roll(interior, -1, 0)
        & np.roll(interior, 1, 1)
        & np.roll(interior, -1, 1)
    )
    perimeter = int((interior & ~nbr).sum())
    assert perimeter > 200

    # Smooth AA produces fractional coverage along the entire boundary rather than a 1-bit cutoff.
    fractional = int(((cov > 0.05) & (cov < 0.95)).sum())
    assert fractional > 0.85 * perimeter


def test_enamel_bead_specular_aligned_and_round():
    """Glossy enamel beads are circular (no octagonal faceting) and lit from upper-left."""
    layer = dd.Layer(240, 240, density=1, background=28)
    f = dd.fluid(like=layer, absorbency=0, roughness=0.05)
    f.drop((120, 120), diameter=48, liquid="enamel", wetting=0.15, color="#d62839")
    f.run(1)
    layer.draw_fluid(f, relief=1.2)
    out = dd.fluid_film(f, like=layer)

    cov = np.asarray(out["coverage"].numpy())
    rgb = layer.numpy()[..., :3]

    # Measure boundary radius around the bead center across 32 angles; circularity
    # stays tight (catching octagonal max-filter regression).
    ys, xs = np.nonzero(cov > 0.5)
    cx, cy = float(xs.mean()), float(ys.mean())
    radii = []
    for ang in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False):
        dx, dy = np.cos(ang), np.sin(ang)
        r = 0.0
        for step in np.linspace(1.0, 60.0, 120):
            ix = int(round(cx + dx * step))
            iy = int(round(cy + dy * step))
            if 0 <= ix < cov.shape[1] and 0 <= iy < cov.shape[0] and cov[iy, ix] > 0.5:
                r = step
        radii.append(r)
    radii = np.asarray(radii)
    assert radii.mean() > 14.0
    assert radii.std() / radii.mean() < 0.045

    # Default light comes from upper-left (-3*pi/4): peak specular highlight must be in
    # the upper-left quadrant and brighter than the opposite lower-right quadrant.
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    inside = cov > 0.5
    yy, xx = np.indices(lum.shape)
    ul = inside & (xx < cx) & (yy < cy)
    lr = inside & (xx > cx) & (yy > cy)
    assert float(lum[ul].max()) > float(lum[lr].max()) + 0.12
    peak_y, peak_x = np.unravel_index(int(np.argmax(np.where(inside, lum, -1.0))), lum.shape)
    assert peak_x < cx and peak_y < cy


def test_angled_enamel_splatter_has_tapered_rounded_heel():
    """Directional angled enamel splatters taper smoothly at the heel instead of squaring off."""
    layer = dd.Layer(300, 300, density=1, background=245)
    f = dd.fluid(like=layer, absorbency=0.0, roughness=0.10)
    f.splatter((95, 150), diameter=240, energy=0.72, angle="0deg", liquid="enamel", color="#8a1c2b")
    f.run(1.5)
    layer.draw_fluid(f)
    out = dd.fluid_film(f, like=layer)
    cov = np.asarray(out["coverage"].numpy())

    # Isolate the main impact body on the rear side of the impact point (x <= 105).
    body = cov[:, :110] > 0.5
    rows = np.nonzero(body.any(axis=1))[0]
    assert len(rows) > 16
    min_xs = np.array([int(np.argmax(body[y])) for y in rows])

    # A rounded heel curves inward at top and bottom rather than forming a flat vertical wall
    # where the majority of rows share the exact same min_x.
    lo, hi = int(0.15 * len(rows)), int(0.85 * len(rows))
    span = min_xs[lo:hi]
    vals, counts = np.unique(span, return_counts=True)
    assert counts.max() / len(span) < 0.45
    assert int(vals.max() - vals.min()) >= 3

    # Forward fling reaches much farther than the rear heel.
    all_xs = np.nonzero(cov > 0.5)[1]
    assert (int(all_xs.max()) - 95) > 2.2 * (95 - int(all_xs.min()))


def test_multicolor_pour_and_cover_produce_marbled_ribbons():
    """Multi-color pours and cover() form layered marbled ribbons without a nozzle crater."""
    palette = ["#13315c", "#f2c14e", "#f78154", "#4d9078", "#faf3dd"]

    @dd.program(size=(300.0, 300.0), inch=100.0)
    def cover_prog(p, seed: int = 11):
        p.background(242, 240, 236)
        f = dd.fluid(absorbency=0, roughness=0.08)
        f.cover(color=palette, liquid="acrylic")
        p.draw_fluid(f, relief=0.6)

    rgb = dd.render(cover_prog, width=300, height=300).numpy()[..., :3]
    # Measure color-gradient transitions inside the interior (skip outer 20px border).
    inner = rgb[20:-20, 20:-20]
    gx = np.linalg.norm(np.diff(inner, axis=1), axis=-1)
    gy = np.linalg.norm(np.diff(inner, axis=0), axis=-1)
    # Ribbon folds and organic cells create rich crisp color boundaries across the canvas.
    edge_frac = float(((gx[:-1, :] > 0.14) | (gy[:, :-1] > 0.14)).mean())
    assert edge_frac > 0.045

    # Check that a single 2-color pour has no crater dimple at its landing point.
    layer = dd.Layer(240, 240, density=1, background=244)
    f = dd.fluid(like=layer, absorbency=0, roughness=0.08)
    f.pour([[120, 120]], volume_ml=1.2, duration=2.0, width=14, color=["#c0392b", "#f4efe6"], cycles=3)
    f.run(1.0)
    h = np.asarray(f.field("thickness_mm").numpy())
    cy, cx = h.shape[0] // 2, h.shape[1] // 2
    center_h = float(h[cy - 1 : cy + 2, cx - 1 : cx + 2].mean())
    ring_h = float(np.mean([h[cy, cx + 6], h[cy, cx - 6], h[cy + 6, cx], h[cy - 6, cx]]))
    assert center_h > 0.65 * ring_h
