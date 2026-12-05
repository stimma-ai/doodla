"""``doodla gallery``: one HTML page with every contact sheet and benchmark table.

Writes ``out/gallery/index.html``. Images are linked by relative path, so the
page works opened straight from disk or from any static server rooted at the
repository (or at ``out/``).
"""

from __future__ import annotations

import html
import json
import os
import time
from pathlib import Path

from .inputs import ROOT

OUT = ROOT / "out"
SHEETS = OUT / "sheets"
BENCH = ROOT / "bench"

CSS = """
:root { --bg: #f4f2ee; --ink: #201e28; --muted: #78747e; --line: #dcd8d0; --ok: #2a7d4f; --miss: #b3261e; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #17161b; --ink: #ecebef; --muted: #9a96a2; --line: #33313a; --ok: #6fcf97; --miss: #ff8a80; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.5 ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
header { padding: 28px 24px 8px; }
h1 { margin: 0; font-size: 28px; letter-spacing: -0.01em; }
header p { margin: 4px 0 0; color: var(--muted); }
nav { position: sticky; top: 0; background: var(--bg); padding: 10px 24px; border-bottom: 1px solid var(--line);
  display: flex; flex-wrap: wrap; gap: 6px 14px; z-index: 1; }
nav a { color: var(--ink); text-decoration: none; font-weight: 600; }
nav a:hover { text-decoration: underline; }
section { padding: 8px 24px 28px; border-bottom: 1px solid var(--line); }
h2 { font-size: 22px; margin: 18px 0 10px; }
h3 { font-size: 15px; margin: 18px 0 6px; color: var(--muted); font-weight: 600; }
figure { margin: 0 0 18px; }
figure img { max-width: 100%; height: auto; display: block; border: 1px solid var(--line); background: #fff; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 4px; }
details { margin: 10px 0; }
summary { cursor: pointer; color: var(--muted); }
.sweeps { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 14px; margin-top: 10px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; font-size: 14px; margin: 6px 0 4px; }
th, td { padding: 4px 12px 4px 0; text-align: right; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
th { color: var(--muted); font-weight: 600; }
.ok { color: var(--ok); } .miss { color: var(--miss); font-weight: 700; }
.wrap { overflow-x: auto; }
@media (max-width: 600px) { header, nav, section { padding-left: 16px; padding-right: 16px; } }
"""


def _rel(p: Path, base: Path) -> str:
    return Path(os.path.relpath(p, base)).as_posix()


def _bench_table(data: dict) -> str:
    sizes = [str(s) for s in data.get("sizes", [])]
    rows = []
    for group in ("ops", "programs"):
        for name, e in sorted(data.get(group, {}).items()):
            ms = e.get("ms", {})
            first = ms.get(sizes[0]) if sizes else None
            if "error" in e:
                status = '<span class="miss">error</span>'
            elif first is not None and first <= e.get("target_ms", float("inf")):
                status = '<span class="ok">ok</span>'
            else:
                status = '<span class="miss">over</span>'
            cells = "".join(f"<td>{ms[s]:.1f}</td>" if s in ms else "<td>-</td>" for s in sizes)
            rows.append(f"<tr><td>{html.escape(name)}</td><td>{html.escape(e.get('kind', ''))}</td>{cells}"
                        f"<td>{e.get('target_ms', 0):.0f}</td><td>{status}</td></tr>")
    head = "".join(f"<th>{s} px (ms)</th>" for s in sizes)
    threads = data.get("threads")
    note = f"<figcaption>{threads} threads, best of several warm runs</figcaption>" if threads else ""
    return (f'<div class="wrap"><table><tr><th>op</th><th>kind</th>{head}<th>target</th><th></th></tr>'
            f"{''.join(rows)}</table></div>{note}")


def write(path: Path | None = None) -> Path:
    """Writes the gallery page and returns its path."""
    path = path or OUT / "gallery" / "index.html"
    base = path.parent
    base.mkdir(parents=True, exist_ok=True)
    fams: dict[str, dict] = {}
    if SHEETS.is_dir():
        for p in sorted(SHEETS.glob("*.png")):
            # "effects-light.png" belongs to the effects family.
            fams.setdefault(p.stem.split("-")[0], {}).setdefault("showcase", []).append(p)
        for d in sorted(x for x in SHEETS.iterdir() if x.is_dir()):
            fams.setdefault(d.name, {})["sweeps"] = sorted(d.glob("*.png"))
    if BENCH.is_dir():
        for p in sorted(BENCH.glob("*.json")):
            try:
                fams.setdefault(p.stem, {})["bench"] = json.loads(p.read_text())
            except ValueError:
                continue
    stamp = time.strftime("%Y-%m-%d %H:%M")
    parts = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
             "<meta name='viewport' content='width=device-width, initial-scale=1'>",
             f"<title>doodla gallery</title><style>{CSS}</style></head><body>",
             f"<header><h1>doodla gallery</h1><p>Contact sheets and benchmarks, generated {stamp}.</p></header>"]
    if fams:
        parts.append("<nav>" + "".join(f"<a href='#{html.escape(f)}'>{html.escape(f)}</a>" for f in fams) + "</nav>")
    else:
        parts.append("<section><p>No sheets yet. Run <code>./dev sheet</code> and <code>./dev bench</code>.</p></section>")
    for fam, d in fams.items():
        parts.append(f"<section id='{html.escape(fam)}'><h2>{html.escape(fam)}</h2>")
        for sheet in d.get("showcase", []):
            src = _rel(sheet, base)
            parts.append(f"<figure><a href='{src}'><img src='{src}' alt='{html.escape(sheet.stem)} sheet' "
                         f"loading='lazy'></a><figcaption>{html.escape(sheet.stem)}</figcaption></figure>")
        if "bench" in d:
            parts.append("<h3>Benchmarks</h3>" + _bench_table(d["bench"]))
        sweeps = d.get("sweeps") or []
        if sweeps:
            parts.append(f"<details><summary>{len(sweeps)} parameter sweep{'s' if len(sweeps) != 1 else ''}"
                         "</summary><div class='sweeps'>")
            for s in sweeps:
                src = _rel(s, base)
                label = s.stem.removeprefix("sweep-")
                parts.append(f"<figure><a href='{src}'><img src='{src}' alt='{html.escape(label)} sweep' "
                             f"loading='lazy'></a><figcaption>{html.escape(label)}</figcaption></figure>")
            parts.append("</div></details>")
        parts.append("</section>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts))
    return path
