"""Realism regression tests for iconic smoke forms on dark backgrounds.

Verifies the four core visual behaviors tuned in the smoke engine:
1. Delicate curling wisps (single laminar stem unfurling into translucent curls).
2. 3D toroidal smoke rings (dark hollow center, volumetric limbs, rise/expansion, wake).
3. Volumetric billows (self-shadowing tonal contrast and smooth dissolving edges).
4. Shaped rising smoke (`smoke_path` and `smoke_area` stay airy without solid walls).
"""

import numpy as np

import doodla as dd


def _render_smoke(size=200, doc=1000.0, **kw):
    layer = dd.Layer(doc, doc, density=size / doc)
    layer.smoke(**kw)
    rgba = layer.numpy(premultiplied=True)
    assert np.isfinite(rgba).all()
    assert (rgba >= -1e-6).all() and (rgba <= 1.0 + 1e-6).all()
    return rgba


def test_wisps_on_black_laminar_stem_to_curling_filaments():
    rgba = _render_smoke(
        size=240,
        sources=[(500, 965)],
        kind="wisps",
        t=3.4,
        light_angle=-2.5,
        light_color="#f5f8ff",
        ambient="#323844",
    )
    a = rgba[..., 3]
    h, w = a.shape

    # Near the emitter (bottom 15% above source), the stem stays tight and centered.
    stem = a[int(h * 0.82) : int(h * 0.93), :]
    assert stem.max() > 0.25, "laminar stem should be clearly visible"
    xs = np.arange(w)
    stem_profile = stem.mean(axis=0)
    stem_com = float((xs * stem_profile).sum() / stem_profile.sum())
    stem_std = float(np.sqrt((((xs - stem_com) ** 2) * stem_profile).sum() / stem_profile.sum()))
    assert abs(stem_com - w * 0.5) < w * 0.04, f"laminar stem drifted too early: com={stem_com:.1f}"
    assert stem_std < w * 0.04, f"laminar stem should stay narrow, got std={stem_std:.1f} px"

    # Upper curling region spreads wider and stays translucent rather than an opaque tube.
    upper = a[int(h * 0.10) : int(h * 0.60), :]
    assert upper.max() > 0.12, "wisps should rise well into the upper half"
    upper_profile = upper.mean(axis=0)
    upper_com = float((xs * upper_profile).sum() / upper_profile.sum())
    upper_std = float(np.sqrt((((xs - upper_com) ** 2) * upper_profile).sum() / upper_profile.sum()))
    assert upper_std > stem_std * 2.0, "upper wisps should curl and widen past the laminar zone"

    vis = a[a > 0.02]
    assert float((vis <= 0.72).mean()) > 0.85, "wisps should remain gossamer translucent rather than opaque"
    soft_mist = float(((vis >= 0.02) & (vis <= 0.35)).mean())
    assert soft_mist > 0.50, f"wisps should dissolve into soft diffuse mist, got {soft_mist:.2f}"


def test_smoke_ring_has_dark_hollow_center_expansion_and_wake():
    def ring_at(t):
        return _render_smoke(
            size=220,
            sources=[dd.smoke_ring((500, 845), 118, radius_y=52, size=30, start=0.0, stop=0.35, roll=1.0)],
            kind="wisps",
            t=t,
            rise=160,
            spread=0.015,
            life=6.0,
            opacity=2.25,
            backlight=1.2,
            backlight_position=(500, 450),
        )[..., 3]

    early = ring_at(0.9)
    late = ring_at(2.0)
    h, w = late.shape

    # Locate the rising ring's vertical and horizontal extent at both times.
    def ring_metrics(a):
        strong = a > 0.25
        assert strong.any(), "smoke ring should be clearly visible"
        ys, xs = np.where(strong)
        cy = int(round(0.5 * (ys.min() + ys.max())))
        cx = int(round(0.5 * (xs.min() + xs.max())))
        width = int(xs.max() - xs.min())
        return cy, cx, width, int(ys.max())

    cy0, _, w0, _ = ring_metrics(early)
    cy1, cx1, w1, y_bot1 = ring_metrics(late)

    # Ring rises and expands as it travels.
    assert cy1 < cy0 - 15, f"ring should rise with time: y={cy0} -> {cy1}"
    assert w1 > w0 + 4, f"ring should expand as it entrains air: width={w0} -> {w1}"

    # Center of the tilted torus must be a dark hollow hole relative to the bright limbs.
    rim_peak = float(late.max())
    center_patch = late[cy1 - 3 : cy1 + 4, cx1 - 4 : cx1 + 5]
    assert rim_peak > 0.45, f"ring limbs should be bright, got {rim_peak:.3f}"
    assert float(center_patch.mean()) < 0.15 * rim_peak, (
        f"ring center should be hollow/dark: center={center_patch.mean():.3f}, rim={rim_peak:.3f}"
    )

    # Ring edges dissolve into a broad diffuse halo rather than a hard binary silhouette.
    vis_ring = late[late > 0.02]
    mid_ring = float(((vis_ring >= 0.04) & (vis_ring <= 0.55)).mean())
    assert mid_ring > 0.45, f"smoke ring should have a soft diffuse halo, got mid_ring={mid_ring:.2f}"

    # Delicate wispy wake trails below the bottom rim without forming a solid cone.
    wake = late[min(h - 1, y_bot1 + 3) : min(h, y_bot1 + 22), max(0, cx1 - w1 // 2) : min(w, cx1 + w1 // 2)]
    assert wake.max() > 0.008, "smoke ring should leave a visible gossamer wake"
    assert float(wake.mean()) < 0.35 * rim_peak, "wake should remain airy and lighter than the ring"


def test_periodic_smoke_rings_spawn_multiple_separated_rings():
    a = _render_smoke(
        size=200,
        sources=[dd.smoke_ring((500, 910), 56, radius_y=26, size=18, roll=1.0)],
        kind="wisps",
        t=4.6,
        rise=155,
        spread=0.015,
        life=5.8,
        opacity=2.2,
    )[..., 3]
    row_max = a.max(axis=1)
    h = a.shape[0]
    upper_peak = float(row_max[: h // 2].max())
    lower_peak = float(row_max[int(h * 0.55) :].max())
    gap_min = float(row_max[int(h * 0.30) : int(h * 0.65)].min())
    assert upper_peak > 0.25 and lower_peak > 0.25, f"expected two periodic rings, got {upper_peak:.2f}, {lower_peak:.2f}"
    assert gap_min < 0.08, f"expected clean dark space between periodic rings, got min={gap_min:.3f}"


def test_billows_on_black_have_volumetric_shading_and_soft_edges():
    rgba = _render_smoke(
        size=220,
        sources=[dd.smoke_line([(430, 955), (570, 955)], size=52)],
        kind="billows",
        t=4.0,
        wind=35,
        color="#d4d8e0",
        light_angle=-2.35,
        light_color="#fff4e4",
        ambient="#1f2530",
        shadow=1.65,
        backlight=1.3,
        backlight_position=(520, 420),
    )
    a = rgba[..., 3]
    dense = a > 0.35
    assert int(dense.sum()) > 1500, "billows should form a substantial volumetric plume"

    # Unpremultiplied luminance across dense smoke shows clear light-to-shadow modulation.
    rgb = rgba[dense, :3] / np.maximum(a[dense, None], 1e-6)
    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    p10, p90 = np.percentile(lum, [10, 90])
    assert p90 - p10 > 0.12, f"billows should show volumetric self-shadowing contrast: p10={p10:.3f}, p90={p90:.3f}"

    # Edges dissolve smoothly across mid-alpha values rather than forming a hard binary cutout.
    vis = a[a > 0.02]
    mid_alpha = float(((vis >= 0.05) & (vis <= 0.65)).mean())
    assert mid_alpha > 0.35, f"billows should have smooth dissolving edges, got mid_alpha={mid_alpha:.2f}"


def test_shaped_rising_smoke_heart_and_area_stay_airy():
    th = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
    hx = 16.0 * np.sin(th) ** 3
    hy = -(13.0 * np.cos(th) - 5.0 * np.cos(2.0 * th) - 2.0 * np.cos(3.0 * th) - np.cos(4.0 * th))
    heart = [(float(500.0 + 11.5 * x), float(720.0 + 11.5 * y)) for x, y in zip(hx, hy)]

    a_heart = _render_smoke(
        size=220,
        sources=dd.smoke_path(heart, closed=True, emission=0.22, size=5.0, start=0.0, stop=0.75),
        kind="wisps",
        t=0.95,
        rise=120,
        turbulence=0.38,
        scale=175,
        laminar=40,
        spread=0.05,
        opacity=1.35,
        seed=5,
    )[..., 3]
    vis_h = a_heart[a_heart > 0.02]
    assert vis_h.size > 800, "rising smoke heart should cover a clear region"
    assert float(vis_h.mean()) < 0.55, f"heart path should stay airy, not a solid white wall (mean={vis_h.mean():.2f})"
    assert float((vis_h > 0.92).mean()) < 0.05, "heart path should not saturate into an opaque border"

    # Filled area emitter (`smoke_area`) also breaks up cleanly into translucent tendrils.
    yy, xx = np.mgrid[0:120, 0:120]
    disc = (((xx - 60.0) ** 2 + (yy - 80.0) ** 2) < 22.0**2).astype(np.float32)
    mask = dd.Field(disc, extent=(0.0, 0.0, 1000.0, 1000.0))
    a_area = _render_smoke(
        size=180,
        sources=dd.smoke_area(mask, start=0.0, stop=0.6),
        kind="wisps",
        t=1.2,
        rise=150,
        turbulence=0.45,
        seed=11,
    )[..., 3]
    vis_a = a_area[a_area > 0.02]
    assert vis_a.size > 600, "smoke_area should produce visible rising smoke"
    assert float(vis_a.mean()) < 0.65, f"smoke_area should stay airy, got mean={vis_a.mean():.2f}"


def test_high_turbulence_timed_smoke_has_no_sharp_cracks_or_cutoffs():
    """Strong curl-noise eddies and timed emission windows stay continuous and diffuse."""
    th = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    hx = 500.0 + 16.5 * (16.0 * np.sin(th) ** 3)
    hy = 720.0 - 16.5 * (13.0 * np.cos(th) - 5.0 * np.cos(2.0 * th) - 2.0 * np.cos(3.0 * th) - np.cos(4.0 * th))
    pts = np.stack([hx, hy], 1)
    top_l = pts[(hx < 500.0) & (hy < 680.0)]
    top_r = pts[(hx >= 500.0) & (hy < 680.0)]
    a = _render_smoke(
        size=320,
        sources=[
            dd.smoke_path(top_l, closed=False, emission=0.14, size=18, temperature=1.18, start=0.0, stop=2.2),
            dd.smoke_path(top_r, closed=False, emission=0.14, size=18, temperature=1.08, start=0.0, stop=2.2),
            dd.smoke_point((500.0, 620.0), emission=0.38, size=18, temperature=1.32, start=0.0, stop=2.8),
        ],
        kind="wisps",
        t=3.6,
        rise=160.0,
        wind=24.0,
        turbulence=0.72,
        detail=0.85,
        laminar=45.0,
        spread=0.042,
        opacity=1.35,
        seed=17,
    )[..., 3]
    assert a.max() > 0.12, "drifting plume should remain clearly visible"
    max_step = float(max(np.abs(np.diff(a, axis=1)).max(), np.abs(np.diff(a, axis=0)).max()))
    assert max_step < 0.08, f"high-turbulence smoke should stay smooth without sharp cracks (max_step={max_step:.3f})"
