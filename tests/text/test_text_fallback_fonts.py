"""The Noto fallback script fonts work without font files on disk, as in an installed wheel."""

import subprocess
import sys
import textwrap


def test_script_fallbacks_load_from_the_library_without_files():
    code = textwrap.dedent(
        """
        import os
        os.environ.pop("DOODLA_FONT_DIR", None)
        import doodla as dd
        from doodla.families import text as text_family
        text_family._fallback_font_roots = lambda: []

        def families():
            return {f["family"] for f in dd.fonts()}

        assert "Noto Naskh Arabic" not in families()
        for sample, family in [
            ("مرحبا", "Noto Naskh Arabic"),
            ("שלום", "Noto Sans Hebrew"),
            ("नमस्ते", "Noto Sans Devanagari"),
        ]:
            glyphs = dd.text_layout(sample, font_size=24)["glyphs"]
            assert family in families(), family
            assert {g["font"] for g in glyphs} == {family}, glyphs
            assert not any(g["missing"] for g in glyphs), glyphs
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
