"""The shaded materials: chrome, plastic, enamel, inflate, gel, holo_foil, wax_seal, clay."""

import numpy as np
import pytest

import doodla as dd
from doodla.sheets import call

N = 160


def ground(value=(0.93, 0.91, 0.86), n=N, density=1.0, alpha=1.0):
    a = np.zeros((n, n, 4), np.float32)
    a[..., :3] = np.asarray(value, np.float32) * alpha
    a[..., 3] = alpha
    return dd.Layer.from_numpy(a, density=density)


def disc(n=N, r=0.3, density=1.0):
    yy, xx = (np.mgrid[0:n, 0:n].astype(np.float32) + 0.5) / density
    s = n / density
    return dd.Field(np.clip(s * r - np.hypot(xx - s / 2, yy - s / 2) + 0.5, 0, 1).astype(np.float32),
                    extent=(0, 0, s, s))


def square(n=N, a=0.25, b=0.75):
    c = np.zeros((n, n), np.float32)
    c[int(a * n) : int(b * n), int(a * n) : int(b * n)] = 1
    return dd.Field(c, extent=(0, 0, n, n))


def run(op, lay, inch=200, **kw):
    call(op, lay, inch=inch, **kw)
    return lay.numpy()


SHAPE_OPS = ["chrome", "plastic", "enamel", "inflate", "gel", "holo_foil", "clay"]


@pytest.mark.parametrize("op", SHAPE_OPS + ["wax_seal"])
def test_every_material_runs_and_keeps_far_paper(op):
    for value in ((0.93, 0.91, 0.86), (0.1, 0.11, 0.13)):
        lay = ground(value)
        before = lay.numpy().copy()
        kw = {"design": disc(r=0.15)} if op == "wax_seal" else {"shape": disc()}
        out = run(op, lay, **kw)
        assert np.isfinite(out).all()
        assert np.allclose(out[2, 2], before[2, 2], atol=2e-3), (op, out[2, 2])
        assert np.abs(out - before).max() > 0.1, op


@pytest.mark.parametrize("op", SHAPE_OPS)
def test_empty_shape_is_an_error(op):
    with pytest.raises(ValueError, match="empty"):
        run(op, ground(), shape=dd.Field(np.empty((3, 0), np.float32)))


def test_chrome_shows_sky_above_and_ground_below_the_horizon():
    out = run("chrome", ground(), shape=square())
    top, bottom = out[50, 80, :3], out[110, 80, :3]
    assert top[2] > bottom[2] + 0.2, (top, bottom)  # blue sky over dark ground
    assert top[2] > top[0], top
    gold = run("chrome", ground(), shape=square(), metal="gold")[50, 80, :3]
    assert gold[0] > gold[2] + 0.15, gold
    # The horizon follows horizon=.
    low = run("chrome", ground(), shape=square(), horizon=115)
    assert low[105, 80, 2] > out[105, 80, 2] + 0.2


def test_plastic_keeps_its_body_color():
    out = run("plastic", ground(), shape=square(), color="#d8262e")
    # Away from the clear-coat highlight the body is the color itself.
    face = out[50:110, 50:110, :3].reshape(-1, 3)
    c = face[np.argsort(face.sum(1))[len(face) // 4]]
    assert c[0] > 0.6 and c[1] < 0.3 and c[2] < 0.3, c


def test_enamel_lines_follow_the_artwork_and_rims_are_metal():
    a = ground().numpy()
    cov = square().numpy()
    a[:80, :, :3] = np.where(cov[:80, :, None] > 0, (0.9, 0.2, 0.25), a[:80, :, :3])
    a[80:, :, :3] = np.where(cov[80:, :, None] > 0, (0.15, 0.35, 0.85), a[80:, :, :3])
    lay = dd.Layer.from_numpy(a)
    out = run("enamel", lay, shape=square(), metal="gold", line_width=4, rim=5)
    red, blue = out[60, 80, :3], out[100, 80, :3]
    assert red[0] > red[2] + 0.3 and blue[2] > blue[0] + 0.3, (red, blue)
    line = out[77:80, 80, :3].mean(0)
    rim = out[80, 42, :3]
    # Gold where the colors meet and around the outline: warm and not either fill.
    for m in (line, rim):
        assert m[0] > m[2] + 0.1 and abs(m[0] - red[0]) + abs(m[2] - blue[2]) > 0.2, (line, rim)


def test_inflate_swells_and_casts_a_contact_shadow():
    out = run("inflate", ground(), shape=disc(), finish="matte", color="#4a8dff", light_angle="-90deg")
    # Lit from the top: the upper slope is lighter than the lower one, and the paper
    # just below the disc is in shadow.
    assert out[50, 80, :3].mean() > out[110, 80, :3].mean() + 0.05
    assert out[132, 80, 0] < 0.9, out[132, 80]
    glossy = run("inflate", ground(), shape=disc(), finish="glossy", color="#4a8dff")
    assert glossy[40:120, 40:120, :3].max() > out[40:120, 40:120, :3].max()


def test_gel_shows_what_is_beneath_and_keeps_transparency():
    a = ground().numpy()
    a[:, ::8, :3] = 0.1
    a[:, 1::8, :3] = 0.1
    lay = dd.Layer.from_numpy(a)
    out = run("gel", lay, shape=disc(r=0.35))
    inside = out[70:90, 60:100, 0]
    assert inside.max() - inside.min() > 0.3  # the stripes show through
    tinted = run("gel", dd.Layer.from_numpy(a.copy()), shape=disc(r=0.35), tint_color="#3fb6ff", saturation=2)
    assert tinted[80, 80, 2] > tinted[80, 80, 0] + 0.1
    clear = dd.Layer(N, N)
    assert run("gel", clear, shape=disc())[80, 80, 3] == 0.0


def _chroma(px):
    return (px.max(-1) - px.min(-1)).mean()


def test_holo_foil_is_colorful_and_its_styles_differ():
    rb = run("holo_foil", ground((0.1, 0.1, 0.1)), shape=square())[50:110, 50:110, :3]
    plain = run("holo_foil", ground((0.1, 0.1, 0.1)), shape=square(), strength=0)[50:110, 50:110, :3]
    assert _chroma(rb) > _chroma(plain) + 0.05
    pearl = run("holo_foil", ground((0.1, 0.1, 0.1)), shape=square(), style="pearl")[50:110, 50:110, :3]
    oil = run("holo_foil", ground((0.1, 0.1, 0.1)), shape=square(), style="oil")[50:110, 50:110, :3]
    assert pearl.mean() > oil.mean() + 0.05
    for pattern in ("lines", "mosaic", "sparkle"):
        p = run("holo_foil", ground((0.1, 0.1, 0.1)), shape=square(), pattern=pattern)[50:110, 50:110, :3]
        assert np.abs(p - rb).mean() > 0.02, pattern


def test_wax_seal_pours_around_the_design_and_raises_it():
    cov = np.zeros((N, N), np.float32)
    cov[70:90, 60:100] = 1
    design = dd.Field(cov, extent=(0, 0, N, N))
    out = run("wax_seal", ground(), design=design, radius=50, light_angle="-90deg")
    plain = run("wax_seal", ground(), center=(80, 80), radius=50, light_angle="-90deg")
    wax = out[80, 40, :3]
    assert wax[0] > wax[1] + 0.2, wax  # red wax beyond the design
    # The design stands up: its top edge catches the light differently from the plain face.
    assert np.abs(out[68:72, 60:100] - plain[68:72, 60:100]).max() > 0.05
    assert np.allclose(out[2, 2], ground().numpy()[2, 2], atol=2e-3)


def test_clay_fingerprints_and_texture_mark_the_surface():
    kw = dict(shape=square(), inch=100)
    smooth = run("clay", ground(), fingerprints=0, texture=0, **kw)
    marked = run("clay", ground(), fingerprints=1, texture=1, ridge=2.0, **kw)
    assert np.abs(marked[60:100, 60:100] - smooth[60:100, 60:100]).max() > 0.04


@dd.program(size=(320, 160), inch=100)
def _materials(p):
    p.background(230)
    yy, xx = np.mgrid[0:160, 0:320].astype(np.float32) + 0.5
    a = np.clip(40 - np.hypot(xx - 80, yy - 80), 0, 1).astype(np.float32)
    b = np.clip(40 - np.hypot(xx - 230, yy - 80), 0, 1).astype(np.float32)
    p.inflate(dd.Field(a, extent=(0, 0, 320, 160)))
    p.plastic(dd.Field(b, extent=(0, 0, 320, 160)))


def test_materials_match_in_a_region():
    full = dd.render(_materials, density=1, facts=False).numpy()
    for region in ((60, 60, 40, 40), (210, 60, 40, 40)):
        part = dd.render(_materials, density=1, region=region, facts=False).numpy()
        x, y, w, h = region
        assert np.abs(full[y : y + h, x : x + w] - part).max() < 0.03, region


@pytest.mark.parametrize("op", ["chrome", "inflate", "gel", "clay"])
def test_preview_fidelity(op):
    lo = run(op, ground(n=80), shape=disc(80), inch=100)
    hi = run(op, ground(n=160, density=2.0), shape=disc(160, density=2.0), inch=100)
    hi = hi.reshape(80, 2, 80, 2, 4).mean((1, 3))
    assert np.abs(lo - hi).mean() < 0.03, np.abs(lo - hi).mean()


def test_materials_deterministic_across_thread_counts():
    import os
    import subprocess
    import sys

    code = (
        "import numpy as np, doodla as dd; from doodla.sheets import call; "
        "yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) + 0.5; "
        "f = dd.Field(np.clip(38.0 - np.hypot(xx - 64, yy - 64), 0, 1).astype(np.float32), extent=(0, 0, 128, 128)); "
        "outs = []\n"
        "for op in ('chrome', 'inflate', 'gel', 'clay', 'holo_foil', 'enamel'):\n"
        "    a = np.ones((128, 128, 4), np.float32); a[..., :3] = (0.9, 0.88, 0.84)\n"
        "    l = dd.Layer.from_numpy(a); call(op, l, shape=f, inch=100); outs.append(l.numpy().ravel())\n"
        "o = np.concatenate(outs); print(f'{o.sum():.6f},{np.abs(np.diff(o)).sum():.6f}')"
    )
    r1 = subprocess.check_output([sys.executable, "-c", code], env={**os.environ, "RAYON_NUM_THREADS": "1"}, text=True)
    rn = subprocess.check_output([sys.executable, "-c", code], env={**os.environ, "RAYON_NUM_THREADS": "8"}, text=True)
    assert r1 == rn
