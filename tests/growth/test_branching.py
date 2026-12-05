import numpy as np
import pytest

import doodla as dd

SIZE = (400, 400)

GENERATORS = {
    "tree": {},
    "roots": {},
    "veins": {},
    "rivers": {},
    "vine": {},
    "lightning": {},
    "frost": {},
    "cracks": {},
    "aggregate": {"particles": 1500},
    "lsystem": {},
    "differential_growth": {"steps": 150},
    "colonize": {"start": (200, 390), "spacing": 15},
}


def segments(lines):
    return sum(len(l) - 1 for l in lines)


@pytest.mark.parametrize("name", list(GENERATORS))
def test_generators_return_tapered_lines_inside_the_canvas(name):
    lines = getattr(dd, name)(size=SIZE, seed=3, **GENERATORS[name])
    assert isinstance(lines, list) and len(lines) > 0
    for l in lines:
        a = np.asarray(l)
        assert a.ndim == 2 and a.shape[1] == 3 and len(a) >= 2
        assert np.isfinite(a).all()
        assert (a[:, 2] >= 0).all()
    pts = np.concatenate([np.asarray(l)[:, :2] for l in lines])
    assert pts.min() > -40 and pts.max() < 440
    assert segments(lines) > 20


@pytest.mark.parametrize("name", list(GENERATORS))
def test_generators_are_seeded(name):
    a = getattr(dd, name)(size=SIZE, seed=3, **GENERATORS[name])
    b = getattr(dd, name)(size=SIZE, seed=3, **GENERATORS[name])
    assert len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("name", ["tree", "vine", "frost", "cracks", "aggregate", "lsystem", "lightning", "rivers"])
def test_progress_shows_part_grown(name):
    kw = GENERATORS[name]
    full = segments(getattr(dd, name)(size=SIZE, seed=2, t=1.0, **kw))
    part = segments(getattr(dd, name)(size=SIZE, seed=2, t=0.35, **kw))
    assert 0 < part < full


def test_tree_trunk_is_widest_and_tips_are_thin():
    lines = dd.tree(size=SIZE, seed=1)
    widths = np.concatenate([np.asarray(l)[:, 2] for l in lines])
    trunk = np.asarray(lines[0])
    assert trunk[0, 2] == pytest.approx(widths.max())
    assert np.median([np.asarray(l)[-1, 2] for l in lines]) < trunk[0, 2] * 0.2


def test_tree_grows_inside_a_crown_shape():
    crown = [(100, 50), (300, 50), (300, 250), (100, 250)]
    lines = dd.tree(size=SIZE, crown=crown, base=(200, 390), seed=4, twigs=0)
    tips = np.array([np.asarray(l)[-1, :2] for l in lines])
    inside = (tips[:, 0] > 80) & (tips[:, 0] < 320) & (tips[:, 1] > 30) & (tips[:, 1] < 270)
    assert inside.mean() > 0.8


def test_avoid_keeps_branches_out():
    block = [(150, 100), (250, 100), (250, 200), (150, 200)]
    lines = dd.colonize(start=(200, 390), inside=[(20, 20), (380, 20), (380, 380), (20, 380)], spacing=12,
                        avoid=block, size=SIZE, seed=1, smooth=0)
    pts = np.concatenate([np.asarray(l)[:, :2] for l in lines])
    inside = (pts[:, 0] > 155) & (pts[:, 0] < 245) & (pts[:, 1] > 105) & (pts[:, 1] < 195)
    assert inside.sum() == 0


def test_vine_follows_its_path():
    path = np.stack([np.linspace(20, 380, 50), np.full(50, 200.0)], 1)
    lines = dd.vine(path=path, size=SIZE, seed=1, wave=6, spacing=20)
    stem = np.asarray(lines[0])
    assert np.abs(stem[:, 1] - 200).max() < 40
    assert stem[:, 0].max() - stem[:, 0].min() > 300


def test_lsystem_custom_rules():
    lines = dd.lsystem(axiom="F", rules="F=F[+F]F[-F]F", iterations=3, angle="25deg", size=SIZE, base=(200, 390),
                       height=300, jitter=0)
    pts = np.concatenate([np.asarray(l)[:, :2] for l in lines])
    assert pts[:, 1].max() == pytest.approx(390, abs=1)
    assert pts[:, 1].min() == pytest.approx(90, abs=3)
    with pytest.raises(ValueError):
        dd.lsystem(axiom="F", rules="F", size=SIZE)


def test_cracks_meet_to_make_cells():
    for style in ["mud", "paint", "glaze", "shatter"]:
        lines = dd.cracks(style=style, size=SIZE, seed=1)
        assert len(lines) >= 8, style


def test_differential_growth_stays_inside():
    circle = [(200 + 150 * np.cos(a), 200 + 150 * np.sin(a)) for a in np.linspace(0, 6.28, 64, endpoint=False)]
    lines = dd.differential_growth(size=SIZE, inside=circle, steps=300, seed=1)
    pts = np.asarray(lines[0])[:, :2]
    assert (np.hypot(pts[:, 0] - 200, pts[:, 1] - 200) < 152).all()
    assert len(pts) > 200


def test_draw_branches_with_leaves_and_blossoms():
    layer = dd.Layer(200, 200, density=1.0, background="white")
    lines = dd.tree(like=layer, seed=2)
    bare = layer.copy().draw_branches(lines).numpy()
    leafy = layer.copy().draw_branches(lines, leaves=1.0, blossoms=0.5, leaf_color="#00a000").numpy()
    green = (leafy[..., 1] > leafy[..., 0] + 0.2).mean()
    assert green > 0.01
    assert (bare[..., 1] > bare[..., 0] + 0.2).mean() == 0
    dark = (bare[..., 0] < 0.5).mean()
    assert 0.005 < dark < 0.5


def test_as_pressure_for_strokes():
    pts, size = dd.as_pressure(dd.tree(size=SIZE, seed=1))
    assert size > 0
    assert all(0 <= a[:, 2].min() and a[:, 2].max() <= 1 for a in pts)


def test_inside_a_program_uses_the_canvas():
    @dd.program(size=(300, 200))
    def prog(p, seed: int = 1, t: float = 0.0):
        p.background(255)
        p.draw_branches(dd.tree(seed=seed), leaves=0.5)

    img = dd.render(prog, width=150)
    a = img.numpy()
    assert a.shape[:2] == (100, 150)
    assert (a[..., 0] < 0.5).mean() > 0.005


def test_deterministic_across_threads(deterministic):
    deterministic(
        """
        import doodla as dd
        img = dd.Layer(200, 200, density=1.0, background="white")
        img.draw_branches(dd.aggregate(like=img, particles=2000, seed=3))
        img.draw_branches(dd.differential_growth(like=img, steps=120, seed=3), color="red")
        img.draw_branches(dd.tree(like=img, seed=3), leaves=0.7)
        """
    )
