"""Hand-written parts of the ``filters`` family.

``Layer.lut`` accepts a path to a ``.cube`` file as well as the file's text (the
engine never touches files, so the path is read here), or just a built-in ``look``.
"""

from __future__ import annotations

import os

from .. import _native

_Layer = _native.Layer


def _is_cube_text(s: str) -> bool:
    # Table text has more than one line; a path never does. A one-line string is
    # text only when it is not an existing file.
    if "\n" in s:
        return True
    if os.path.isfile(s):
        return False
    u = s.upper()
    return "LUT_3D_SIZE" in u or "LUT_1D_SIZE" in u


def read_cube(path: str | os.PathLike) -> str:
    """The text of a ``.cube`` file, for ``Layer.lut``."""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def _install(ns: dict) -> None:
    op = _Layer.lut

    def lut(self, cube=None, *args, **kwargs):
        if cube is None:
            return op(self, *args, **kwargs)
        if isinstance(cube, os.PathLike) or (isinstance(cube, str) and not _is_cube_text(cube)):
            if not os.path.isfile(cube):
                raise FileNotFoundError(f"lut: no .cube file at '{os.fspath(cube)}'")
            cube = read_cube(cube)
        return op(self, cube, *args, **kwargs)

    lut.__signature__ = op.__signature__
    lut.__doc__ = op.__doc__
    lut.__name__ = lut.__qualname__ = "lut"
    _Layer.lut = lut
    ns["read_cube"] = read_cube
