"""Refuses to build a wheel without the fonts: an empty font package would install
cleanly and leave CJK text drawing as boxes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class FontsPresent(BuildHookInterface):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name != "wheel" or version == "editable":
            return
        spec = importlib.util.spec_from_file_location("fetch_fonts", Path(self.root) / "fetch_fonts.py")
        fetch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fetch)
        missing = [n for n, _, digest, size in fetch.FONTS if not fetch.is_good(fetch.FONTS_DIR / n, digest, size)]
        if missing:
            raise RuntimeError(f"fonts missing or changed: {', '.join(missing)}. Run: python fetch_fonts.py")
