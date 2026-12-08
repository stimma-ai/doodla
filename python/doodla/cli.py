"""The ``doodla`` command line.

    doodla render program.py -p key=value ... [--long-edge N | --dpi N] [--bleed [LEN]] [-o out.png] [--facts f.json]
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
from pathlib import Path


def _parse_props(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"-p expects name=value, got '{it}'")
        k, v = it.split("=", 1)
        out[k.strip()] = v
    return out


def _floats(text: str | None, n: int, what: str):
    if text is None:
        return None
    parts = [float(x) for x in text.replace(" ", "").split(",")]
    if len(parts) != n:
        raise ValueError(f"{what} expects {n} comma-separated numbers")
    return tuple(parts)


def _cmd_render(a) -> int:
    import json

    from .render import render

    img = render(a.program, _parse_props(a.prop), width=a.width, height=a.height, dpi=a.dpi, density=a.density,
                 long_edge=a.long_edge, seed=a.seed, t=a.t, region=_floats(a.region, 4, "--region"), only=a.only,
                 bleed=a.bleed)
    out = a.output or str(Path(a.program.split(":")[0]).with_suffix(".png").name)
    img.save(out, bits=a.bits, quality=a.quality)
    res = f"  {img.dpi:g} dpi" if img.dpi else ""
    print(f"{out}  {img.width}x{img.height} px{res}  {img.timings['total_ms']:.0f} ms")
    for w in img.warnings:
        print(f"warning: {w}")
    if a.facts:
        Path(a.facts).write_text(json.dumps(img.facts, indent=2) + "\n")
        print(f"facts: {a.facts}")
    return 0


def _cmd_props(a) -> int:
    import json

    from .program import load_program

    prog = load_program(a.program)
    print(json.dumps({"program": prog.name, "size": list(prog.size), "inch": prog.inch, "props": prog.props()},
                     indent=2))
    return 0


def _cmd_look(a) -> int:
    from .look import look

    target = a.image
    if target.split(":")[0].endswith(".py"):
        from .render import render

        target = render(target, _parse_props(a.prop), width=a.width, long_edge=a.long_edge)
    elif a.density:
        from ._native import load_image

        target = load_image(target, a.density)
    out = a.output or "look.png"
    look(target, grid=not a.no_grid, region=_floats(a.region, 4, "--region"), only=a.only, step=a.step,
         facts=a.facts, path=out)
    print(out)
    return 0


def _cmd_gallery(a) -> int:
    from .gallery import write

    print(write())
    return 0


def _cmd_docs(a) -> int:
    from .docs import write

    for p in write():
        print(p)
    return 0


def _cmd_sheet(a) -> int:
    from . import sheets

    written = sheets.run(a.family, sweeps=not a.no_sweeps, ops=a.op or None)
    if sheets.last_failures:
        print(f"\n{len(written)} sheets written; failed: {', '.join(sheets.last_failures)}", file=sys.stderr)
        return 1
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

    s = sub.add_parser(
        "render", help="render a program to PNG or JPEG",
        description="Render a program. Pick the size with one of --long-edge, --width, --height, --dpi or "
                    "--density; by default the long edge is 1024 px. Preview with --long-edge 1024, print with "
                    "--dpi 300 (the file then records 300 dpi).")
    s.add_argument("program", help="program.py, or program.py:name when the file has several")
    s.add_argument("-p", "--prop", action="append", metavar="NAME=VALUE", help="set a prop (repeatable)")
    s.add_argument("-o", "--output", help="output .png or .jpg (default: <program>.png)")
    s.add_argument("--long-edge", type=int, metavar="PX",
                   help="pixels on the longer side, portrait or landscape (default 1024)")
    s.add_argument("--width", type=int, metavar="PX", help="width in pixels (the height follows the document)")
    s.add_argument("--height", type=int, metavar="PX", help="height in pixels (the width follows the document)")
    s.add_argument("--dpi", type=float,
                   help="print resolution in pixels per inch, for documents sized in inches, mm or points; "
                        "the file records it")
    s.add_argument("--density", type=float, help="pixels per document unit")
    s.add_argument("--seed", type=int, help="random seed (default: the program's seed prop)")
    s.add_argument("--t", type=float, help="time in seconds (default: the program's t prop)")
    s.add_argument("--region", metavar="X,Y,W,H", help="render only this rectangle (document units)")
    s.add_argument("--only", metavar="LAYER", help="render one named layer on transparency")
    s.add_argument("--bleed", nargs="?", const=True, metavar="LENGTH",
                   help="render for a print shop, past the trim by this bleed (default 0.125in; e.g. 3mm)")
    s.add_argument("--bits", type=int, default=8, choices=(8, 16), help="PNG bits per channel")
    s.add_argument("--quality", type=int, default=92, help="JPEG quality")
    s.add_argument("--facts", metavar="FILE", help="write facts as JSON")
    s.set_defaults(fn=_cmd_render)

    s = sub.add_parser("props", help="a program's props as JSON")
    s.add_argument("program")
    s.set_defaults(fn=_cmd_props)

    s = sub.add_parser("look", help="inspection view: grid, region crop, one layer")
    s.add_argument("image", help="an image file, or a program.py to render first")
    s.add_argument("-o", "--output", help="where to write the view (default look.png)")
    s.add_argument("--grid", action="store_true", default=True, help="coordinate grid (the default)")
    s.add_argument("--no-grid", action="store_true", help="no coordinate grid")
    s.add_argument("--step", type=float, help="grid step in document units")
    s.add_argument("--region", metavar="X,Y,W,H", help="crop to this rectangle (document units)")
    s.add_argument("--only", metavar="LAYER", help="one named layer on a checkerboard (programs only)")
    s.add_argument("--density", type=float, help="pixels per document unit of an image file (default 1)")
    s.add_argument("--facts", action="store_true", help="outline ink boxes and clear space (programs only)")
    s.add_argument("-p", "--prop", action="append", metavar="NAME=VALUE", help="set a prop of a program (repeatable)")
    s.add_argument("--width", type=int, help="render width for a program")
    s.add_argument("--long-edge", type=int, metavar="PX", help="render a program with this many pixels on its "
                   "longer side")
    s.set_defaults(fn=_cmd_look)

    s = sub.add_parser("gallery", help="out/gallery/index.html with every sheet and benchmark")
    s.set_defaults(fn=_cmd_gallery)

    s = sub.add_parser("docs", help="generate docs/api/")
    s.set_defaults(fn=_cmd_docs)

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
    from .render import ProgramError

    a = parser().parse_args(argv)
    try:
        return a.fn(a) or 0
    except (ProgramError, ValueError, TypeError, FileNotFoundError, OSError) as e:
        print(f"doodla: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
