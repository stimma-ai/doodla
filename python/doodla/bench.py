"""Benchmarks: every registered op at 1024 x 1024 and 2048 x 2048, plus each
family's showcase programs.

Each op runs on a fresh copy of a standard input (``doodla.inputs``), once to
warm up and then several times; the best time counts. Results print as a table
against the targets in ``docs/DESIGN.md`` and are written to
``bench/<family>.json``. With ``compare=True`` the table also shows the change
against the numbers already in that file.

Targets at 1024 x 1024: filters 30 ms, materials 500 ms, everything else 150 ms,
unless the family's sheet module lists its own in ``TARGETS`` (heavy filters say
150 there).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from . import inputs, sheets

ROOT = inputs.ROOT
BENCH_DIR = ROOT / "bench"
SIZES = (1024, 2048)
DEFAULT_TARGETS = {"filter": 30.0, "material": 500.0}
OTHER_TARGET = 150.0


def target_for(spec: dict, module) -> float:
    """The 1024 x 1024 target in milliseconds for an op."""
    own = getattr(module, "TARGETS", {}) if module else {}
    if spec["name"] in own:
        return float(own[spec["name"]])
    return DEFAULT_TARGETS.get(spec["kind"], OTHER_TARGET)


def _time(fn, prepare, runs: int, budget: float) -> float:
    """Best wall time of ``fn(prepare())`` in milliseconds, after one warm-up run.
    Stops early once ``budget`` seconds have been spent."""
    fn(prepare())
    best = float("inf")
    start = time.perf_counter()
    for i in range(runs):
        arg = prepare()
        t0 = time.perf_counter()
        fn(arg)
        best = min(best, time.perf_counter() - t0)
        if i >= 1 and time.perf_counter() - start > budget:
            break
    return best * 1000.0


def make_object(obj_type: str, base, module=None):
    """A fresh engine object of ``obj_type`` for timing its methods: from the family
    sheet module's ``OBJECTS[obj_type](base)`` when given, else from the constructor
    op of the same name with standard arguments."""
    make = getattr(module, "OBJECTS", {}).get(obj_type) if module else None
    if make is not None:
        return make(base)
    if not sheets._has(obj_type):
        raise LookupError(f"no '{obj_type}' constructor op to make an object with; add OBJECTS['{obj_type}'] "
                          f"to the family's sheet module")
    args, obj = sheets.working_args(obj_type, base, module)
    return obj


def time_op(op: str, px: int, module=None, runs: int = 5, budget: float = 4.0) -> float:
    """Best time in milliseconds of one op on a ``px``-square standard input.
    Methods run on a fresh object for every run (made outside the timing)."""
    spec = sheets.spec(op)
    base = sheets.input_for(op, px, module)
    if spec["kind"] == "method":
        obj_type = op.partition(".")[0]
        kw = dict(getattr(module, "ARGS", {}).get(op, {}) if module else {})
        kw.update({p["name"]: v for p in spec["params"] if p["required"] and p["name"] not in kw
                   for v in [sheets._standard_value(p, base, spec["kind"])] if v is not None})
        missing = [p["name"] for p in spec["params"] if p["required"] and p["name"] not in kw]
        if missing:
            raise sheets.NeedsInput(f"{op} needs {', '.join(missing)}; give a value in ARGS in "
                                    f"sheets/{spec['family']}.py")
        return _time(lambda o: sheets.call(op, o, **kw), lambda: make_object(obj_type, base, module), runs, budget)
    args, _ = sheets.working_args(op, base, module)
    if spec["kind"] in ("filter", "material"):
        return _time(lambda layer: sheets.call(op, layer, **args), base.copy, runs, budget)
    return _time(lambda _: sheets.call(op, None, **{"like": base, **args}), lambda: None, runs, budget)


def time_program(program, px: int, runs: int = 3, budget: float = 6.0) -> float:
    """Best time in milliseconds to render a program ``px`` pixels on its long edge."""
    from .render import render

    return _time(lambda _: render(program, width=px), lambda: None, runs, budget)


def run_family(family: str, sizes=SIZES, ops: list[str] | None = None) -> dict:
    """Benchmarks one family and returns the results as plain data."""
    if family == "video":
        from . import _video_bench

        return _video_bench.run_video(ops=ops)
    mod = sheets.module(family)
    result: dict[str, Any] = {
        "family": family,
        "sizes": list(sizes),
        "threads": int(os.environ.get("RAYON_NUM_THREADS") or os.cpu_count() or 1),
        "ops": {},
        "programs": {},
    }
    known = {s["name"] for s in sheets.specs(family)} | set(getattr(mod, "PROGRAMS", {}) if mod else {})
    unknown = [o for o in (ops or []) if o not in known]
    if unknown:
        raise ValueError(f"{family} has no op or program named {', '.join(map(repr, unknown))}")
    for spec in sheets.specs(family):
        name = spec["name"]
        if ops and name not in ops:
            continue
        entry = {"kind": spec["kind"], "target_ms": target_for(spec, mod), "ms": {}}
        for px in sizes:
            try:
                entry["ms"][str(px)] = round(time_op(name, px, mod, runs=5 if px <= 1024 else 3), 2)
            except Exception as e:  # noqa: BLE001 - a failing op is reported, not fatal
                entry["error"] = f"{type(e).__name__}: {e}"
                break
        result["ops"][name] = entry
    for name, prog in (getattr(mod, "PROGRAMS", {}) if mod else {}).items():
        if ops and name not in ops:
            continue
        entry = {"kind": "program", "target_ms": 2000.0, "ms": {}}
        for px in sizes:
            try:
                entry["ms"][str(px)] = round(time_program(prog, px), 2)
            except Exception as e:  # noqa: BLE001
                entry["error"] = f"{type(e).__name__}: {e}"
                break
        result["programs"][name] = entry
    return result


def load(family: str) -> dict | None:
    """The committed numbers for a family, or None."""
    path = BENCH_DIR / f"{family}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def table(result: dict, previous: dict | None = None) -> str:
    """The results as a plain-text table, with the change against ``previous``."""
    if result.get("family") == "video":
        from . import _video_bench

        return _video_bench.table_video(result, previous)
    sizes = [str(s) for s in result["sizes"]]
    head = ["op", "kind"] + [f"{s} ms" for s in sizes] + ["target", ""]
    if previous:
        head.append(f"vs saved ({sizes[0]})")
    rows = [head]
    for group in ("ops", "programs"):
        for name, e in result[group].items():
            ms = e["ms"]
            first = ms.get(sizes[0])
            status = "n/a" if "error" in e else ("ok" if first is not None and first <= e["target_ms"] else "MISS")
            row = [name, e["kind"]] + [f"{ms[s]:.1f}" if s in ms else "-" for s in sizes]
            row += [f"{e['target_ms']:.0f}", status]
            if previous:
                old = previous.get(group, {}).get(name, {}).get("ms", {}).get(sizes[0])
                if old and first:
                    row.append(f"{(first - old) / old * 100:+.0f}%")
                else:
                    row.append("new")
            rows.append(row)
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = []
    for i, r in enumerate(rows):
        cells = [c.ljust(w) if j < 2 else c.rjust(w) for j, (c, w) in enumerate(zip(r, widths))]
        lines.append("  ".join(cells).rstrip())
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    errors = [f"  {n}: {e['error']}" for g in ("ops", "programs") for n, e in result[g].items() if "error" in e]
    if errors:
        lines += ["", "not timed (give arguments in the sheet module's ARGS):"] + errors
    return "\n".join(lines)


def run(family: str = "all", sizes=SIZES, compare: bool = False, write: bool = True,
        ops: list[str] | None = None) -> dict[str, dict]:
    """Benchmarks ``family`` (or every family), prints a table per family and writes
    ``bench/<family>.json`` unless ``write`` is false. Returns results by family."""
    fams = sheets.families() if family == "all" else [family]
    out = {}
    for fam in fams:
        if fam != "video":
            has_ops = any(s["kind"] != "method" for s in sheets.specs(fam))
            mod = sheets.module(fam)
            if not has_ops and not getattr(mod, "PROGRAMS", None):
                continue
        previous = load(fam)
        t0 = time.perf_counter()
        result = run_family(fam, sizes, ops)
        print(f"\n{fam}  ({time.perf_counter() - t0:.1f} s, {result['threads']} threads)")
        print(table(result, previous if compare else None))
        if write and not ops:
            BENCH_DIR.mkdir(exist_ok=True)
            (BENCH_DIR / f"{fam}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        out[fam] = result
    sys.stdout.flush()
    return out


def misses(results: dict[str, dict]) -> list[str]:
    """Ops and programs over their target at the first size."""
    out = []
    for fam, r in results.items():
        s = str(r["sizes"][0])
        for g in ("ops", "programs"):
            for n, e in r[g].items():
                if "error" not in e and e["ms"].get(s, 0) > e["target_ms"]:
                    out.append(f"{fam}/{n}")
    return out
