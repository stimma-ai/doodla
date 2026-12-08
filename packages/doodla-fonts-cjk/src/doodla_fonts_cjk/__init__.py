"""Chinese, Japanese and Korean fonts for doodla.

Noto Sans CJK and Noto Serif CJK as variable font collections (weights 100 to 900
for the sans, 200 to 900 for the serif), each with Simplified Chinese, Traditional
Chinese (Taiwan and Hong Kong), Japanese and Korean faces. doodla loads them on its
own the first time a program draws CJK text; there is nothing to call.
"""

from __future__ import annotations

from pathlib import Path

__version__ = "1.0.0"

#: Folder holding the font files.
FONTS_DIR = Path(__file__).resolve().parent / "fonts"
#: Noto Sans CJK: families "Noto Sans CJK SC", "... TC", "... HK", "... JP", "... KR".
SANS = FONTS_DIR / "NotoSansCJK-VF.otf.ttc"
#: Noto Serif CJK: families "Noto Serif CJK SC", "... TC", "... HK", "... JP", "... KR".
SERIF = FONTS_DIR / "NotoSerifCJK-VF.otf.ttc"


def font_paths() -> dict[str, Path]:
    """The font collections by design: ``{"sans": path, "serif": path}``."""
    return {"sans": SANS, "serif": SERIF}
