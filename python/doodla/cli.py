"""The ``doodla`` command line.

    doodla render program.py -p key=value ... [--width N] [-o out.png] [--facts f.json]
    doodla props program.py
    doodla help [op]
    doodla ops [family]
    doodla look image.png [--grid] [--region x,y,w,h] [-o look.png]
    doodla sheet <family|all> [--no-sweeps] [--op name]
    doodla bench [family|all] [--compare] [--op name] [--no-write]
    doodla gallery
"""

from __future__ import annotations

import argparse
import sys


def _cmd_sheet(a) -> int:
    from . import sheets

    written = sheets.run(a.family, sweeps=not a.no_sweeps, ops=a.op or None)
    if not written:
        print(f"nothing to draw for '{a.family}'", file=sys.stderr)
        return 1
    return 0


def _cmd_bench(a) -> int:
    from . import bench

    sizes = tuple(int(s) for s in a.sizes.split(",")) if a.sizes else bench.SIZES
    results = bench.run(a.family, sizes=sizes, compare=a.compare, write=not a.no_write, ops=a.op or None)
    missed = bench.misses(results)
    if missed:
        print(f"\nover target: {', '.join(missed)}")
    return 0


def _cmd_ops(a) -> int:
    from . import sheets

    for s in sheets.specs(a.family):
        print(f"{s['name']:<24} {s['family']:<10} {s['kind']:<12} {s['doc'].split('. ')[0].rstrip('.')}")
    return 0


def _cmd_help(a) -> int:
    from . import _ops

    _ops.help(a.op)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="doodla", description="A drawing library for agents.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sheet", help="write contact sheets under out/sheets/")
    s.add_argument("family", nargs="?", default="all")
    s.add_argument("--no-sweeps", action="store_true", help="only the showcase sheet")
    s.add_argument("--op", action="append", help="only these ops' sweep sheets")
    s.set_defaults(fn=_cmd_sheet)

    s = sub.add_parser("bench", help="time every op against its target; writes bench/<family>.json")
    s.add_argument("family", nargs="?", default="all")
    s.add_argument("--compare", action="store_true", help="show the change against the saved numbers")
    s.add_argument("--op", action="append", help="only these ops (results are not saved)")
    s.add_argument("--sizes", help="comma-separated square sizes in pixels (default 1024,2048)")
    s.add_argument("--no-write", action="store_true", help="do not update bench/<family>.json")
    s.set_defaults(fn=_cmd_bench)

    s = sub.add_parser("ops", help="list ops, optionally one family's")
    s.add_argument("family", nargs="?", default=None)
    s.set_defaults(fn=_cmd_ops)

    s = sub.add_parser("help", help="an op's documentation and parameters")
    s.add_argument("op", nargs="?", default=None)
    s.set_defaults(fn=_cmd_help)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except (ValueError, TypeError, FileNotFoundError) as e:
        print(f"doodla: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
