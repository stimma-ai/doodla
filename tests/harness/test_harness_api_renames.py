"""The 0.2 API: one spelling per idea, old keywords fail with an error that names the
new one, and the program's time reaches every animated op."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd
from doodla import _native, _ops


def _specs() -> dict:
    return {s["name"]: s for s in _ops.ops()}


def test_rename_table_points_at_real_ops_and_names():
    specs = _specs()
    for ops, old, new in _native.renamed():
        for op in ops:
            assert op in specs, f"renamed: no op named {op!r}"
            names = {p["name"] for p in specs[op]["params"]}
            assert old not in names, f"{op}() still has {old!r}"
            if all(c.islower() or c.isdigit() or c == "_" for c in new):
                assert new in names, f"{op}() has no {new!r} for {old!r}"


def test_old_keywords_fail_naming_the_new_one():
    with pytest.raises(TypeError, match=r"tree\(\) has no argument 't': it is called 'progress' now"):
        dd.tree(extent=(100, 100), t=0.5)
    f = dd.noise(extent=(16, 16))
    with pytest.raises(TypeError, match="'mix'"):
        f.mix(f, t=0.5)


def test_program_time_reaches_animated_ops():
    def prog(explicit: bool):
        @dd.program(size=(128, 96))
        def art(p, t=0.0):
            p.background("#161a28")
            if explicit:
                p.clouds(wind=6, t=t)
            else:
                p.clouds(wind=6)

        return art

    for explicit in (False, True):
        a = dd.render(prog(explicit), t=0, width=128).numpy()
        b = dd.render(prog(explicit), t=2, width=128).numpy()
        assert np.abs(a - b).max() > 0.05, f"clouds did not move with explicit={explicit}"
    # Implicit and explicit time draw the same frame.
    a = dd.render(prog(False), t=2, width=128).numpy()
    b = dd.render(prog(True), t=2, width=128).numpy()
    assert np.array_equal(a, b)


def test_time_outside_a_program_is_zero():
    a = dd.Canvas(64, 48)
    b = dd.Canvas(64, 48)
    a.clouds(seed=1)
    b.clouds(seed=1, t=0)
    assert np.array_equal(a.numpy(), b.numpy())
