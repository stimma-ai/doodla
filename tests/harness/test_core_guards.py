"""Argument checks and numeric robustness of the core and the dispatcher."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import doodla as dd
from doodla import _native, _ops


def test_explicit_none_uses_the_default():
    layer = dd.Layer(4, 4, background="white")
    layer.blur(radius=None)


def test_huge_density_blur_finishes():
    code = "import doodla as dd; dd.Layer(1e-39, 1e-39, density=1e39).blur(1); print('done')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert "done" in r.stdout, r.stderr[-2000:]


def test_unusable_masks_are_rejected():
    black = dd.Layer(1, 1, background="black")
    empty = dd.Field(np.empty((1, 0), np.float32))
    with pytest.raises(ValueError, match="invert: mask: the Field is empty"):
        black.invert(mask=empty)
    with pytest.raises(ValueError, match="empty"):
        empty.sample(0, 0)
    with pytest.raises(ValueError, match="invert: mask: the Field must contain only finite numbers"):
        black.invert(mask=dd.Field(np.array([[np.nan]], np.float32)))
    with pytest.raises(ValueError, match="invert: amount"):
        black.invert(amount=dd.Field(np.array([[np.inf]], np.float32)))
    assert np.isfinite(black.numpy()).all()


def test_layer_mask_covers_only_its_placement():
    layer = dd.Layer(3, 1, background="black")
    layer.invert(mask=dd.Layer(1, 1, background="white"))
    px = layer.numpy()
    assert px[0, 0, 0] > 0.99 and px[0, 1, 0] < 0.01 and px[0, 2, 0] < 0.01


def test_layer_geometry_is_checked():
    for kw in ({"density": float("inf")}, {"density": float("nan")}, {"density": 0}):
        with pytest.raises(ValueError):
            dd.Layer(1, 1, **kw)
    with pytest.raises(ValueError, match="over the limit"):
        dd.Layer(1e6, 1e6)
    with pytest.raises(ValueError):
        dd.Layer.from_numpy(np.zeros((1, 1, 4), np.float32), density=0)
    with pytest.raises(ValueError, match="at least one pixel"):
        dd.Layer.from_numpy(np.empty((1, 0, 4), np.float32))


def test_tiny_alpha_round_trips():
    a = np.array([[[1, 0, 0, 1e-40]]], np.float32)
    out = dd.Layer.from_numpy(a).numpy()
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[0, 0, :3], [1, 0, 0], atol=1e-5)


def test_nan_colors_are_rejected():
    with pytest.raises(ValueError):
        dd.Canvas(1, 1).background(float("nan"))
    with pytest.raises(ValueError):
        dd.Layer(1, 1, background=(float("nan"), 0, 0))


def test_additive_blend_sums_coverage():
    dst = dd.Layer.from_numpy(np.array([[[1, 0, 0, 0.5]]], np.float32))
    src = dd.Layer.from_numpy(np.array([[[0, 0, 1, 0.5]]], np.float32))
    _native.composite(dst, src, "add")
    np.testing.assert_allclose(dst.numpy(premultiplied=True)[0, 0], [0.5, 0, 0.5, 1.0], atol=1e-6)


def test_resampled_alpha_stays_in_range():
    a = np.array([[[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]], np.float32)
    c = dd.Canvas.wrap(dd.Layer.from_numpy(a))
    c.resize(12, 1)
    alpha = c.numpy()[..., 3]
    assert alpha.min() >= 0 and alpha.max() <= 1


def test_negative_seed_reaches_ops():
    @dd.program(size=(8, 8))
    def noisy(p):
        dd.noise(scale=4)
        p.background(128)

    dd.render(noisy, density=1, seed=-1, facts=False)


def test_a_parameter_given_twice_by_aliases():
    with pytest.raises(TypeError, match="multiple values"):
        dd.Layer(1, 1).blur(radius=0, Radius=3)


def test_python_names_must_be_unique(monkeypatch):
    spec = {"name": "dup_op", "family": "first", "kind": "constructor", "doc": "", "params": []}
    monkeypatch.setattr(_native, "ops", lambda: [spec, {**spec, "family": "second"}])
    with pytest.raises(RuntimeError, match="family 'first'.*family 'second'"):
        _ops.install({})


def test_every_registered_op_name_is_unique():
    names = [s["name"] for s in dd.ops()]
    assert len(names) == len(set(names))


_KERNELS = textwrap.dedent("""
    import sys
    import numpy as np
    import doodla as dd
    from doodla import _native
    rng = np.random.default_rng(3)
    a = rng.random((67, 53, 4), dtype=np.float32)
    a[..., 3] = np.where(rng.random((67, 53)) < 0.2, 0, a[..., 3])
    b = rng.random((67, 53, 4), dtype=np.float32)
    out = []
    for mode in _native.blend_modes():
        d = dd.Layer.from_numpy(a)
        _native.composite(d, dd.Layer.from_numpy(b), mode, 0.7)
        out.append(d.numpy(premultiplied=True))
    for edges in ("transparent", "extend", "wrap"):
        for radius in (2, 9, 40):
            for linear in (True, False):
                out.append(dd.Layer.from_numpy(a).blur(radius, edges=edges, linear=linear).numpy(premultiplied=True))
    c = dd.Canvas.wrap(dd.Layer.from_numpy(a))
    c.resize(150, 31)
    out.append(c.numpy(premultiplied=True))
    np.save(sys.argv[1], np.concatenate([o.ravel() for o in out]))
""")


def _kernels(tmp_path, **env):
    path = tmp_path / f"k{len(list(tmp_path.iterdir()))}.npy"
    r = subprocess.run([sys.executable, "-c", _KERNELS, str(path)], env={**os.environ, **env},
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return np.load(path)


def test_vector_paths_match_the_scalar_fallback(tmp_path):
    vec = _kernels(tmp_path, DOODLA_SIMD="1")
    scalar = _kernels(tmp_path, DOODLA_SIMD="0")
    assert np.isfinite(vec).all() and np.isfinite(scalar).all()
    np.testing.assert_allclose(vec, scalar, atol=2e-5)


def test_kernels_do_not_depend_on_thread_count(tmp_path):
    one = _kernels(tmp_path, RAYON_NUM_THREADS="1")
    many = _kernels(tmp_path, RAYON_NUM_THREADS="7")
    np.testing.assert_array_equal(one, many)
