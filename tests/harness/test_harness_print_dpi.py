"""Renders with a physical size write their resolution into PNG and JPEG files."""

from __future__ import annotations

import struct
import subprocess
import sys
import zlib

import pytest

import doodla as dd


@dd.program(size=("2in", "1in"))
def tag(p):
    p.background(255)
    p.fill(0)
    p.circle(72, 36, 30)


@dd.program(size=(200, 100))
def plain(p):
    p.background(255)


def png_dpi(path):
    data = open(path, "rb").read()
    i = 8
    while i < len(data):
        n, kind = struct.unpack(">I4s", data[i:i + 8])
        if kind == b"pHYs":
            x, y, unit = struct.unpack(">IIB", data[i + 8:i + 17])
            assert zlib.crc32(data[i + 4:i + 17]) == struct.unpack(">I", data[i + 17:i + 21])[0]
            return x * 0.0254 if unit == 1 else None
        i += 12 + n
    return None


def jpeg_dpi(path):
    data = open(path, "rb").read()
    at = data.find(b"JFIF\x00")
    unit = data[at + 7]
    x = struct.unpack(">H", data[at + 8:at + 10])[0]
    return float(x) if unit == 1 else None


@pytest.mark.parametrize("dpi", [150, 300])
def test_png_and_jpeg_carry_the_render_dpi(tmp_path, dpi):
    img = dd.render(tag, dpi=dpi)
    assert img.size == (2 * dpi, dpi)
    assert img.dpi == pytest.approx(dpi)
    assert png_dpi(img.save(tmp_path / "a.png")) == pytest.approx(dpi, abs=0.02)
    assert jpeg_dpi(img.save(tmp_path / "a.jpg")) == pytest.approx(dpi)
    assert png_dpi(img.save(tmp_path / "b.png", bits=16)) == pytest.approx(dpi, abs=0.02)


def test_physical_document_records_its_resolution_at_any_size(tmp_path):
    img = dd.render(tag, long_edge=300)  # 2 inches across: 150 dpi
    assert img.dpi == pytest.approx(150)
    assert png_dpi(img.save(tmp_path / "a.png")) == pytest.approx(150, abs=0.02)


def test_unit_document_has_no_resolution(tmp_path):
    img = dd.render(plain, width=200)
    assert img.dpi is None
    assert png_dpi(img.save(tmp_path / "a.png")) is None


def test_cli_dpi_and_long_edge(tmp_path):
    src = tmp_path / "tag.py"
    src.write_text("import doodla as dd\n\n@dd.program(size=('5in', '7in'))\ndef tag(p):\n    p.background(255)\n")
    out = tmp_path / "t.png"
    r = subprocess.run([sys.executable, "-m", "doodla", "render", str(src), "--dpi", "300", "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert png_dpi(out) == pytest.approx(300, abs=0.02)
    r = subprocess.run([sys.executable, "-m", "doodla", "render", str(src), "--long-edge", "1024", "-o", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "731x1024" in r.stdout


def test_every_cli_flag_has_help():
    import argparse

    from doodla.cli import parser

    sub = next(a for a in parser()._actions if isinstance(a, argparse._SubParsersAction))
    for name, cmd in sub.choices.items():
        for action in cmd._actions:
            if action.option_strings and action.dest != "help":
                assert action.help, f"doodla {name} {action.option_strings[0]} has no help text"
