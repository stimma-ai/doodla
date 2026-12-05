"""Shared test helpers.

``assert_golden(img, name, tol=...)`` compares a render with
``tests/golden/<name>.png``; run with ``DOODLA_BLESS=1`` to record or update the
golden images. ``assert_deterministic(source)`` runs a snippet under two thread
counts and checks the pixels are byte-identical.

Both are available as fixtures (``golden``, ``deterministic``) and as plain
functions: ``from conftest import assert_golden``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"
REPO = Path(__file__).resolve().parents[1]


def _pixels(img) -> np.ndarray:
    """Float RGBA pixels of an Image, a Layer or an array."""
    if hasattr(img, "numpy"):
        return np.asarray(img.numpy(), np.float32)
    return np.asarray(img, np.float32)


def assert_golden(img, name: str, tol: float = 2.0 / 255, mean_tol: float = 0.5 / 255) -> None:
    """Compares ``img`` with the golden PNG ``tests/golden/<name>.png``.

    Fails when any channel of any pixel differs by more than ``tol`` or the mean
    difference exceeds ``mean_tol`` (both 0..1). With ``DOODLA_BLESS=1`` the golden
    image is written instead. Goldens are 16-bit PNGs so the tolerance is not
    eaten by quantization."""
    import doodla as dd

    path = GOLDEN_DIR / f"{name}.png"
    px = _pixels(img)
    bad = ~np.isfinite(px)
    if bad.any():
        y, x, c = np.argwhere(bad)[0]
        pytest.fail(f"{name}: {int(bad.sum())} samples are not finite numbers (first at x={x}, y={y}, channel {c})")
    layer = img if isinstance(img, dd.Layer) else dd.Layer.from_numpy(px)
    if os.environ.get("DOODLA_BLESS") == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        layer.save(str(path), bits=16)
        return
    if not path.is_file():
        pytest.fail(f"no golden image {path.relative_to(REPO)}; run with DOODLA_BLESS=1 to record it")
    want = dd.load_image(str(path)).numpy()
    if want.shape != px.shape:
        pytest.fail(f"{name}: size {px.shape[1]}x{px.shape[0]} differs from golden {want.shape[1]}x{want.shape[0]}")
    # Compare premultiplied so fully transparent pixels' colors do not matter.
    a = px.copy()
    b = want.copy()
    a[..., :3] *= a[..., 3:4]
    b[..., :3] *= b[..., 3:4]
    diff = np.abs(a - b)
    worst, mean = float(diff.max()), float(diff.mean())
    if worst > tol or mean > mean_tol:
        out = REPO / "out" / "golden-failures"
        out.mkdir(parents=True, exist_ok=True)
        layer.save(str(out / f"{name}.png"))
        pytest.fail(
            f"{name}: differs from golden (largest {worst * 255:.1f}/255, mean {mean * 255:.2f}/255); "
            f"see out/golden-failures/{name}.png, or DOODLA_BLESS=1 to accept"
        )


def pixels_digest(source: str, threads: int) -> str:
    """Runs ``source`` in a fresh interpreter with ``threads`` worker threads and
    returns a hash of the pixels of the value it leaves in ``img``."""
    code = textwrap.dedent(source) + textwrap.dedent(
        """
        import hashlib as _h, numpy as _np
        _a = _np.ascontiguousarray(img.numpy(premultiplied=True), _np.float32)
        print("DIGEST", _h.sha256(_a.tobytes()).hexdigest(), _a.shape)
        """
    )
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=REPO, timeout=300)
    if r.returncode != 0:
        pytest.fail(f"snippet failed with {threads} threads:\n{r.stderr[-2000:]}")
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("DIGEST")][-1]
    return line


def assert_deterministic(source: str, threads: tuple[int, int] = (1, 7)) -> None:
    """Asserts that ``source`` (Python that assigns a Layer or Image to ``img``)
    produces byte-identical pixels under two thread counts."""
    a, b = (pixels_digest(source, t) for t in threads)
    assert a == b, f"pixels differ between {threads[0]} and {threads[1]} threads"


@pytest.fixture
def golden():
    """The ``assert_golden`` helper as a fixture."""
    return assert_golden


@pytest.fixture
def deterministic():
    """The ``assert_deterministic`` helper as a fixture."""
    return assert_deterministic


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
