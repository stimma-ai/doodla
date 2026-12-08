"""A region render of a growth program has exactly the pixels of the same area of the
full render: every generator lays out over the whole document, not the region."""

import numpy as np
import pytest

import doodla as dd


def _region_matches(prog, region, density=1.0, tol=1e-4, one_pass=True):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y, w, h = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    if one_pass:
        # Declared reach: one pass over the region and its margin, not the whole document.
        assert part.timings.get("region_passes") is None
    return got


def _draw(p, lines, **kw):
    p.background(255)
    p.draw_branches(lines, color="black", **kw)


@dd.program(size=(320, 320))
def tree_prog(p):
    _draw(p, dd.tree(seed=7), leaves=0.6, leaf_size=8, blossoms=0.2)


@dd.program(size=(320, 320))
def vine_prog(p):
    _draw(p, dd.vine(seed=3), leaves=0.9)


@dd.program(size=(320, 320))
def wreath_prog(p):
    _draw(p, dd.wreath(seed=2), leaves=0.8, leaf_shape="olive", blossoms=0.2, blossom_shape="berry")


@dd.program(size=(320, 320))
def garland_prog(p):
    _draw(p, dd.garland(seed=2), leaves=0.8, leaf_shape="ivy")


@dd.program(size=(320, 320))
def lightning_prog(p):
    _draw(p, dd.lightning(seed=4, branches=1.5), fade=0.8)


@dd.program(size=(320, 320))
def frost_prog(p):
    _draw(p, dd.frost(seed=1), fade=0.5)


@dd.program(size=(320, 320))
def cracks_prog(p):
    _draw(p, dd.cracks(style="paint", seed=1))


@dd.program(size=(320, 320))
def others_prog(p):
    p.background(255)
    for lines in (dd.roots(seed=1), dd.veins(seed=1), dd.rivers(seed=1), dd.aggregate(seed=1, particles=800),
                  dd.lsystem(seed=1), dd.differential_growth(seed=1, steps=80),
                  dd.colonize(start=(160, 300), seed=1, spacing=20)):
        p.draw_branches(lines, color="black", thickness=0.5)


@dd.program(size=(320, 320))
def rd_prog(p):
    f = dd.reaction_diffusion(pattern="maze", scale=20, steps=1000, seed=7)
    p.image(dd.colorize(f, ["black", "white"]), *p.extent[:2])


@dd.program(size=(320, 320))
def rd_inside_prog(p):
    mask = dd.text_field("go", x=160, y=230, font_size=220, align="center", weight=900)
    f = dd.reaction_diffusion(pattern="coral", scale=10, grow_from=mask, inside=mask, progress=0.6, seed=3)
    p.image(dd.colorize(f, ["black", "white"]), *p.extent[:2])


@dd.program(size=(320, 320))
def rd_tile_prog(p):
    f = dd.reaction_diffusion(pattern="spots", scale=24, tile=True, output="smooth", seed=2)
    p.image(dd.colorize(f, ["black", "white"]), *p.extent[:2])


PROGRAMS = [tree_prog, vine_prog, wreath_prog, garland_prog, lightning_prog, frost_prog, cracks_prog, others_prog,
            rd_prog, rd_inside_prog, rd_tile_prog]


#: Programs that pass a Field to a growth op: the Field is made for just the region in
#: a region render, so those renders cover the whole document (and still match).
WHOLE = {rd_inside_prog}


@pytest.mark.parametrize("prog", PROGRAMS, ids=lambda p: p.fn.__name__)
def test_region_matches_the_full_render(prog):
    a = _region_matches(prog, (84, 100, 112, 104), one_pass=prog not in WHOLE)
    b = _region_matches(prog, (10, 6, 120, 90), one_pass=prog not in WHOLE)
    # The regions are not blank: they really show the pattern or the branches.
    assert max(a[..., :3].std(), b[..., :3].std()) > 0.01


@pytest.mark.parametrize("prog", [tree_prog, rd_prog, rd_inside_prog], ids=lambda p: p.fn.__name__)
def test_region_matches_at_another_density(prog):
    _region_matches(prog, (17, 203, 61, 57), density=2.0, one_pass=prog not in WHOLE)
    _region_matches(prog, (250, 0, 70, 40), density=1.5, one_pass=prog not in WHOLE)


def test_explicit_size_is_kept_inside_a_program():
    seen = {}

    @dd.program(size=(320, 320))
    def prog(p):
        seen["lines"] = dd.tree(extent=(100, 100), seed=1)

    dd.render(prog, density=1, region=(200, 200, 40, 40), facts=False)
    pts = np.concatenate([np.asarray(l)[:, :2] for l in seen["lines"]])
    assert pts.max() < 110
    np.testing.assert_array_equal(np.concatenate(seen["lines"]), np.concatenate(dd.tree(extent=(100, 100), seed=1)))
