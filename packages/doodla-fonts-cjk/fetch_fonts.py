#!/usr/bin/env python3
"""Downloads the CJK fonts this package ships into ``src/doodla_fonts_cjk/fonts/``.

The fonts are too large to keep in the repository, so they are fetched from the
upstream Noto CJK repository at a pinned commit and checked against their SHA-256
before a build. Files already present with the right hash are kept.

    python fetch_fonts.py           fetch what is missing
    python fetch_fonts.py --check   only verify; exit 1 if a font is missing or wrong
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

#: Upstream commit holding Noto Sans CJK 2.004 and Noto Serif CJK 2.003.
COMMIT = "f8d157532fbfaeda587e826d4cd5b21a49186f7c"
BASE = f"https://raw.githubusercontent.com/notofonts/noto-cjk/{COMMIT}/"

#: File name in the package, upstream path, SHA-256, size in bytes.
FONTS = [
    ("NotoSansCJK-VF.otf.ttc", "Sans/Variable/OTC/NotoSansCJK-VF.otf.ttc",
     "d3d8256cdec8dbcb3552284bc6b20c734dd60c2ee9df83b5758e34807c4bac32", 32682580),
    ("NotoSerifCJK-VF.otf.ttc", "Serif/Variable/OTC/NotoSerifCJK-VF.otf.ttc",
     "24720ea76c8b13e822059d155cefb0f9f6be1cfdee1e2bb67b61c96067de42c9", 57488648),
]

FONTS_DIR = Path(__file__).resolve().parent / "src" / "doodla_fonts_cjk" / "fonts"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_good(path: Path, digest: str, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def fetch(name: str, upstream: str, digest: str, size: int) -> None:
    dest = FONTS_DIR / name
    FONTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=FONTS_DIR, suffix=".part", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(BASE + upstream, timeout=120) as resp:
                while chunk := resp.read(1 << 20):
                    tmp.write(chunk)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    if not is_good(tmp_path, digest, size):
        tmp_path.unlink(missing_ok=True)
        raise SystemExit(f"{name}: the download does not match the pinned SHA-256")
    tmp_path.replace(dest)


def main(argv: list[str]) -> int:
    check_only = "--check" in argv
    bad = 0
    for name, upstream, digest, size in FONTS:
        path = FONTS_DIR / name
        if is_good(path, digest, size):
            print(f"ok       {name}")
            continue
        if check_only:
            print(f"missing  {name}")
            bad += 1
            continue
        print(f"fetching {name} ({size / 1e6:.1f} MB)")
        fetch(name, upstream, digest, size)
        print(f"ok       {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
