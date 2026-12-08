"""Contact sheets: labeled grids of rendered cells.

- ``grid(cells, labels, cols=, cell=, title=)`` composes a sheet from Layers,
  Fields, numpy arrays, Pillow images or image paths.
- ``sweep(op)`` builds a sheet for any registered op automatically: one row per
  numeric parameter, stepped across its ``sweep`` range on a standard input.
- ``showcase(family)`` runs ``sheets/<family>.py`` and saves its sheet.
- ``run(family)`` writes the showcase and every sweep for a family under
  ``out/sheets/``.

A showcase module ``sheets/<family>.py`` defines ``sheet()``, which returns a
Pillow image, a Layer, or a list of ``(label, cell)`` pairs (laid out with
``grid``). It may also define:

- ``TITLE``: the sheet title (default: the family name).
- ``ARGS``: ``{op: {param: value}}`` used by sweeps and benchmarks for required
  parameters or better-looking defaults.
- ``INPUTS``: ``{op: "scene" | "shapes" | "gradients" | "paper" | <photo name>}``,
  the standard input a sweep or benchmark uses for that op (default: paper for
  ops that draw along a path or into a shape, the scene otherwise).
- ``PROGRAMS``: ``{name: program}`` showcase programs the benchmark times.
- ``TARGETS``: ``{op: milliseconds}`` benchmark targets at 1024 x 1024 that
  differ from the defaults (simple filters 30, heavy filters 150, materials 500).
- ``SKIP_SWEEP``: op names that get no automatic sweep sheet.

Sheets need Pillow.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import numpy as np

from . import _native, inputs
from ._native import Field, Layer

ROOT = inputs.ROOT
SHEETS_DIR = ROOT / "sheets"
OUT_DIR = ROOT / "out" / "sheets"

BG = (244, 242, 238)
INK = (32, 30, 40)
MUTED = (120, 116, 126)
#: Default inch for sheets and benchmarks: a 1000-unit document is 10 inches.
INCH = 100.0


# ---------------------------------------------------------------------------
# Conversion to Pillow


def checker(w: int, h: int, size: int = 12):
    """A light gray checkerboard, the usual backdrop for transparency."""
    from PIL import Image

    yy, xx = np.mgrid[0:h, 0:w]
    c = (((xx // size) + (yy // size)) % 2).astype(np.float32)
    v = (0.80 + 0.12 * c)[..., None]
    return Image.fromarray((np.repeat(v, 3, -1) * 255).astype(np.uint8))


def field_rgb(a: np.ndarray) -> np.ndarray:
    """A field as gray RGB, rescaled to 0..1 when its values fall outside."""
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    if lo < -1e-6 or hi > 1 + 1e-6:
        a = (a - lo) / max(hi - lo, 1e-12)
    a = np.clip(a, 0, 1)
    return np.repeat(a[..., None], 3, -1)


def to_pil(cell: Any, backdrop: str = "checker"):
    """Converts a Layer, Field, numpy array, Pillow image or image path to an RGB
    Pillow image. Transparency is shown over ``backdrop`` ("checker", "white",
    "black")."""
    from PIL import Image

    if isinstance(cell, (str, Path)):
        cell = Image.open(cell)
    if isinstance(cell, Image.Image):
        if cell.mode in ("RGBA", "LA", "P"):
            rgba = cell.convert("RGBA")
            return _over_backdrop(np.asarray(rgba, np.float32) / 255.0, backdrop)
        return cell.convert("RGB")
    if hasattr(cell, "layers") and hasattr(cell, "layer"):  # a rendered Image
        cell = cell.layer
    if isinstance(cell, Layer):
        return _over_backdrop(cell.numpy(), backdrop)
    if isinstance(cell, Field):
        return Image.fromarray((field_rgb(cell.numpy()) * 255 + 0.5).astype(np.uint8))
    a = np.asarray(cell)
    if a.dtype == np.uint8:
        a = a.astype(np.float32) / 255.0
    if a.ndim == 2:
        return Image.fromarray((field_rgb(a) * 255 + 0.5).astype(np.uint8))
    if a.shape[-1] == 4:
        return _over_backdrop(a, backdrop)
    return Image.fromarray((np.clip(a[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8))


def _over_backdrop(rgba: np.ndarray, backdrop: str):
    from PIL import Image

    h, w = rgba.shape[:2]
    a = np.clip(rgba[..., 3:4], 0, 1)
    rgb = np.clip(rgba[..., :3], 0, 1)
    if np.all(a >= 1.0):
        out = rgb
    else:
        if backdrop == "checker":
            bg = np.asarray(checker(w, h, max(6, min(w, h) // 32)), np.float32) / 255.0
        else:
            bg = np.full((h, w, 3), 1.0 if backdrop == "white" else 0.0, np.float32)
        out = rgb * a + bg * (1 - a)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8))


# ---------------------------------------------------------------------------
# Grid


def _font(size: int):
    return inputs._font(size)


def grid(
    cells: Iterable[Any],
    labels: Iterable[str] | None = None,
    cols: int | None = None,
    cell: int | tuple[int, int] | None = None,
    title: str | None = None,
    notes: str | None = None,
    row_labels: Iterable[str] | None = None,
    backdrop: str = "checker",
    path: str | Path | None = None,
):
    """Composes a labeled contact sheet and returns it as a Pillow image (saved to
    ``path`` when given).

    ``cells`` are Layers, Fields, arrays, Pillow images or paths; ``None`` leaves a
    blank slot. ``cell`` is the size of each slot in pixels (an int or ``(w, h)``);
    by default the largest cell's size, capped at 512. Cells are scaled to fit
    without cropping. ``row_labels`` puts a name at the left of each row.
    """
    from PIL import Image, ImageDraw

    items = list(cells)
    labs = list(labels) if labels is not None else [""] * len(items)
    labs += [""] * (len(items) - len(labs))
    pics = [None if c is None else to_pil(c, backdrop) for c in items]
    if cols is None:
        cols = max(1, min(len(items), math.ceil(math.sqrt(len(items) * 1.4))))
    rows = max(1, math.ceil(len(items) / cols))
    if cell is None:
        sizes = [p.size for p in pics if p is not None] or [(256, 256)]
        cw, ch = max(s[0] for s in sizes), max(s[1] for s in sizes)
        k = min(1.0, 512 / max(cw, ch))
        cw, ch = int(cw * k), int(ch * k)
    elif isinstance(cell, int):
        cw = ch = cell
    else:
        cw, ch = cell
    pad = max(10, cw // 24)
    lab_size = max(12, min(22, cw // 18))
    lab_h = int(lab_size * 1.9) if any(labs) else pad // 2
    rlabs = list(row_labels) if row_labels is not None else []
    rl_size = lab_size
    rl_w = 0
    if rlabs:
        f = _font(rl_size)
        rl_w = int(max(f.getlength(r) for r in rlabs)) + pad
    title_size = max(18, min(40, (cw * cols) // 30))
    title_h = int(title_size * 2.2) if title else 0
    notes_h = int(lab_size * 1.8) if notes else 0
    W = pad + rl_w + cols * (cw + pad)
    H = title_h + notes_h + pad + rows * (ch + lab_h + pad)
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((pad, title_h // 2), title, fill=INK, font=_font(title_size), anchor="lm")
    if notes:
        draw.text((pad, title_h + notes_h // 2), notes, fill=MUTED, font=_font(lab_size), anchor="lm")
    lf = _font(lab_size)
    for i, (pic, lab) in enumerate(zip(pics, labs)):
        r, c = divmod(i, cols)
        x0 = pad + rl_w + c * (cw + pad)
        y0 = title_h + notes_h + pad + r * (ch + lab_h + pad)
        if pic is not None:
            k = min(cw / pic.width, ch / pic.height)
            size = (max(1, round(pic.width * k)), max(1, round(pic.height * k)))
            if size != pic.size:
                pic = pic.resize(size, Image.Resampling.LANCZOS)
            sheet.paste(pic, (x0 + (cw - size[0]) // 2, y0 + (ch - size[1]) // 2))
        if lab:
            text = lab
            while lf.getlength(text) > cw and len(text) > 4:
                text = text[:-2] + "…"
            draw.text((x0 + cw // 2, y0 + ch + lab_h // 2), text, fill=INK, font=lf, anchor="mm")
    for r, rl in enumerate(rlabs[:rows]):
        y0 = title_h + notes_h + pad + r * (ch + lab_h + pad)
        draw.text((pad, y0 + ch // 2), rl, fill=MUTED, font=_font(rl_size), anchor="lm")
    if path is not None:
        save(sheet, path)
    return sheet


def save(sheet, path: str | Path) -> Path:
    """Saves a sheet (Pillow image or Layer), creating folders. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(sheet, Layer):
        sheet.save(str(path))
    else:
        to_pil(sheet).save(path, optimize=False, compress_level=6)
    return path


# ---------------------------------------------------------------------------
# Calling ops generically


def spec(name: str) -> dict:
    """An op's spec as plain data."""
    for s in _native.ops():
        if s["name"] == name:
            return s
    raise ValueError(f"there is no op named '{name}'")


def specs(family: str | None = None) -> list[dict]:
    """Every op spec, or a family's."""
    out = [s for s in _native.ops() if family in (None, "all") or s["family"] == family]
    return sorted(out, key=lambda s: s["name"])


def families() -> list[str]:
    """Every family with at least one op or a showcase sheet."""
    fams = {s["family"] for s in _native.ops()}
    if SHEETS_DIR.is_dir():
        fams |= {p.stem for p in SHEETS_DIR.glob("*.py") if not p.stem.startswith("_")}
    return sorted(fams)


def _stroke(like: Layer, n: int = 64) -> np.ndarray:
    """A gentle S-curve across the middle of the layer, ``(n, 2)`` in document units."""
    x, y, w, h = like.extent
    t = np.linspace(0, 1, n)
    return np.stack([x + w * (0.12 + 0.76 * t), y + h * (0.5 + 0.22 * np.sin(t * 2 * np.pi))], -1).astype(np.float32)


def _blob(like: Layer, n: int = 48) -> np.ndarray:
    """A rounded, slightly irregular closed polygon in the middle of the layer."""
    x, y, w, h = like.extent
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 0.3 * (1 + 0.12 * np.sin(3 * a) + 0.06 * np.cos(5 * a))
    return np.stack([x + w * (0.5 + r * np.cos(a)), y + h * (0.5 + r * np.sin(a))], -1).astype(np.float32)


def _blob_layer(like: Layer) -> Layer:
    """The ``_blob`` shape drawn as a layer: dark ink with antialiased alpha."""
    x0, y0, w, h = like.extent
    n_x, n_y = like.size
    ys = (np.arange(n_y) + 0.5) / n_y - 0.5
    xs = (np.arange(n_x) + 0.5) / n_x - 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    a = np.arctan2(yy, xx)
    r = 0.3 * (1 + 0.12 * np.sin(3 * a) + 0.06 * np.cos(5 * a))
    edge = 1.0 / max(n_x, n_y)
    alpha = np.clip((r - np.hypot(xx, yy)) / edge + 0.5, 0, 1).astype(np.float32)
    rgba = np.zeros((n_y, n_x, 4), np.float32)
    rgba[..., :3] = 0.1
    rgba[..., 3] = alpha
    out = Layer.from_numpy(rgba, density=like.density)
    return out


def _scatter(like: Layer, n: int = 40) -> np.ndarray:
    """Evenly spread pseudo-random points (a fixed golden-ratio sequence)."""
    x, y, w, h = like.extent
    i = np.arange(n) + 0.5
    return np.stack([x + w * ((i * 0.618034) % 1.0), y + h * (i / n)], -1).astype(np.float32)


def _standard_value(p: dict, like: Layer, op_kind: str = "") -> Any:
    """A sensible value for a required parameter, by kind (and, for parameters
    that accept anything, by name)."""
    kind = p["kind"]
    name = p["name"]
    if name == "corners":
        x, y, w, h = like.extent
        return [(x + w * 0.12, y + h * 0.18), (x + w * 0.9, y + h * 0.05), (x + w * 0.96, y + h * 0.95),
                (x + w * 0.05, y + h * 0.82)]
    if kind in ("any", "points", "array"):
        if name in ("points", "seeds", "sites") and op_kind == "field":
            return _scatter(like)
        if name in ("points", "path", "stroke", "line", "polyline"):
            return _stroke(like)
        if name in ("shape", "polygon", "area", "region_shape", "outline"):
            return _blob(like)
        if name in ("art", "artwork", "design", "ink_art"):
            return inputs.shapes(like.width, like.extent[2])
        if name in ("source", "layer", "image", "input"):
            return like
    lo_hi = p["sweep"] or p["range"]
    if p["choices"]:
        return p["choices"][0]
    if kind in ("float", "length", "angle", "scalar"):
        return float(sum(lo_hi) / 2) if lo_hi else 1.0
    if kind == "int":
        return int(sum(lo_hi) / 2) if lo_hi else 1
    if kind == "bool":
        return False
    if kind == "color":
        return "#1b1b3a"
    if kind == "seed":
        return 1
    if kind == "point":
        x, y, w, h = like.extent
        return (x + w / 2, y + h / 2)
    if kind == "rect":
        x, y, w, h = like.extent
        return (x + w * 0.1, y + h * 0.1, w * 0.8, h * 0.8)
    if kind == "field":
        w, h = like.extent[2], like.extent[3]
        return _native.call_op("noise", None, scale=w / 5, _like=like) if _has("noise") else None
    if kind == "layer":
        return inputs.shapes(like.width, like.extent[2])
    if kind == "points":
        x, y, w, h = like.extent
        t = np.linspace(0, 1, 32)
        return [(x + w * (0.1 + 0.8 * a), y + h * (0.5 + 0.3 * math.sin(a * 6.28))) for a in t]
    if kind == "str":
        if name in ("text", "label", "string", "words", "title"):
            return "doodla"
        return None
    return None


def _has(op: str) -> bool:
    return any(s["name"] == op for s in _native.ops())


def input_for(op: str, px: int, module: ModuleType | None = None, doc: float = inputs.DOC) -> Layer:
    """The standard input an op is shown and timed on (``INPUTS`` in its family's
    sheet module, else the scene)."""
    name = getattr(module, "INPUTS", {}).get(op) if module else None
    if name is None:
        # Ops that draw along a path or into a shape read best on plain paper.
        s = spec(op)
        geometric = any(p["required"] and p["name"] in ("points", "path", "shape", "art") for p in s["params"])
        name = "paper" if geometric and s["kind"] in ("filter", "material") else "scene"
    if callable(name):  # a family's own input: name(px, doc) -> Layer
        return name(px, doc)
    if name in ("scene", "shapes", "gradients", "paper"):
        return getattr(inputs, name)(px, doc)
    return inputs.photo(name, px, doc)


def call(op: str, target: Layer | None = None, /, *, seed: int = 1, inch: float = INCH, like: Layer | None = None,
         **kwargs) -> Any:
    """Calls any op generically. Filters and materials run on ``layer`` in place;
    fields fill ``like``'s grid (default: ``layer``'s)."""
    s = spec(op)
    env = {"_seed": seed, "_inch": inch}
    if s["kind"] in ("filter", "material", "method"):
        return _native.call_op(op, target, **kwargs, **env)
    if like is not None and any(p["name"] == "like" for p in s["params"]):
        kwargs.setdefault("like", like)  # an op whose own like= takes the layer (fluid)
    return _native.call_op(op, None, **kwargs, _like=like or target, **env)


def op_args(op: str, base: Layer, module: ModuleType | None = None, args: dict | None = None,
            fill_optional: bool = False) -> dict:
    """Arguments to run ``op`` on ``base`` for sheets and benchmarks: required
    parameters filled by kind, the input layer for a constructor whose first
    parameter takes one, then the family's ``ARGS`` and ``args``."""
    s = spec(op)
    kw = {p["name"]: _standard_value(p, base, s["kind"]) for p in s["params"] if p["required"]}
    if fill_optional:
        # For ops that need one of several optional inputs (a flow or a path, say),
        # supply the first optional geometry input that has a standard value.
        for p in s["params"]:
            if not p["required"] and p["default"] is None and p["kind"] in ("points", "any"):
                v = _standard_value(p, base, s["kind"])
                if v is not None:
                    kw[p["name"]] = v
                    break
    if s["kind"] == "constructor" and s["params"]:
        first = s["params"][0]
        if first["kind"] in ("layer", "field", "any") and first["default"] is None and first["name"] not in kw:
            kw[first["name"]] = base
    if module is not None:
        kw.update(getattr(module, "ARGS", {}).get(op, {}))
    kw.update(args or {})
    return kw


def working_args(op: str, base: Layer, module: ModuleType | None = None, args: dict | None = None,
                 seed: int = 1) -> tuple[dict, Any]:
    """Arguments that run ``op`` on ``base``, and the result of running it once.
    Tries the standard arguments, then a drawn mask in place of a polygon shape,
    then an optional path or flow for ops that need one of several inputs."""
    s = spec(op)
    kw = op_args(op, base, module, args)
    missing = [p["name"] for p in s["params"] if p["required"] and kw.get(p["name"]) is None]
    if missing:
        raise NeedsInput(f"{op} needs {', '.join(missing)}; give a value in ARGS in sheets/{s['family']}.py")
    try:
        return kw, _run(s, op, base, kw, seed)
    except TypeError as e:
        if "expects a Layer or a Field" in str(e):
            # A shape given as a polygon where the op wants a mask: draw it.
            swapped = {k: (_blob_layer(base) if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
            return swapped, _run(s, op, base, swapped, seed)
        fuller = op_args(op, base, module, args, fill_optional=True)
        if fuller.keys() == kw.keys():
            raise
        return fuller, _run(s, op, base, fuller, seed)


def run_op(op: str, base: Layer, args: dict | None = None, seed: int = 1, module: ModuleType | None = None) -> Any:
    """Runs ``op`` on a copy of ``base`` with its required parameters filled in and
    ``args`` applied. Returns the changed Layer, or the op's result for fields and
    constructors."""
    return working_args(op, base, module, args, seed)[1]


def _run(s: dict, op: str, base: Layer, kw: dict, seed: int) -> Any:
    if s["kind"] in ("filter", "material"):
        out = base.copy()
        call(op, out, seed=seed, **kw)
        return out
    return call(op, None, seed=seed, **{"like": base, **kw})


def sweep_range(p: dict) -> tuple[float, float] | None:
    """The range a sweep steps a numeric parameter across: its declared ``sweep``
    range, else its hard range, narrowed to 0..3x the default when the hard range
    is far wider than the default suggests (a bare safety limit)."""
    if p["sweep"]:
        return tuple(p["sweep"])
    r = p["range"]
    d = p["default"]
    if r and all(math.isfinite(v) for v in r):
        lo, hi = r
        if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0 and hi - lo > 50 * d:
            return (max(lo, 0.0), min(hi, 3.0 * d))
        if d is None and p["kind"] == "length" and hi - lo > 1000:
            # An automatic length with only a safety limit: a fifth of an inch at
            # the sheets' scale (100 units per inch) covers fine to bold.
            return (max(lo, 0.0), min(hi, 20.0))
        if abs(lo) < 1e7 and abs(hi) < 1e7:
            return (lo, hi)
    if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0:
        return (0.0, 3.0 * d)
    return None


class NotDrawable(Exception):
    """An op whose result is data rather than a picture; it gets no sweep sheet."""


class NeedsInput(TypeError):
    """An op with a required input no standard value fits (a LUT file, say)."""


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def sweep(op: str, steps: int = 5, px: int = 320, module: ModuleType | None = None, args: dict | None = None):
    """An automatic sheet for one op: one row per numeric parameter, stepped across
    its ``sweep`` range (or its hard range) on a standard input, everything else at
    its default. Enum parameters get a row of their choices. Returns a Pillow image."""
    s = spec(op)
    base = input_for(op, px, module)
    fixed = dict(getattr(module, "ARGS", {}).get(op, {}) if module else {})
    fixed.update(args or {})
    try:
        probe = run_op(op, base, fixed)
    except (TypeError, ValueError) as e:
        if s["kind"] == "constructor":
            raise NotDrawable(f"{op} needs inputs a sweep cannot guess: {e}") from None
        raise
    if not isinstance(probe, (Layer, Field)):
        raise NotDrawable(f"{op} returns {type(probe).__name__}, not a picture")
    rows: list[tuple[str, list[Any], list[str]]] = []
    for p in s["params"]:
        name = p["name"]
        if name in fixed:
            continue
        if p["choices"]:
            vals = list(p["choices"])
        elif p["kind"] in ("float", "length", "angle", "scalar", "int"):
            lo_hi = sweep_range(p)
            if lo_hi is None:
                continue
            lo, hi = lo_hi
            vals = list(np.linspace(lo, hi, steps))
            if p["kind"] == "int":
                vals = sorted({int(round(v)) for v in vals})
            else:
                vals = [float(v) for v in vals]
        else:
            continue
        cells, labels = [], []
        for v in vals:
            try:
                cells.append(run_op(op, base, {**fixed, name: v}))
                labels.append(f"{name}={_fmt(v)}")
            except Exception as e:  # noqa: BLE001 - a failing cell is shown, not fatal
                cells.append(None)
                labels.append(f"{name}={_fmt(v)}: {type(e).__name__}")
        # Every choice of an enum is shown; long rows wrap onto continuation rows.
        per = max(steps, 6)
        for k in range(0, len(cells), per):
            rows.append((name if k == 0 else "", cells[k:k + per], labels[k:k + per]))
    ncols = max([len(r[1]) for r in rows] + [1])
    cells, labels, rnames = [], [], []
    if s["kind"] in ("filter", "material"):
        cells.append(base)
        labels.append("input")
        cells += [None] * (ncols - 1)
        labels += [""] * (ncols - 1)
        rnames.append("")
    if not rows:
        cells.append(run_op(op, base, fixed))
        labels.append("defaults")
        cells += [None] * (ncols - 1)
        labels += [""] * (ncols - 1)
        rnames.append("")
    for name, rc, rl in rows:
        rc = rc + [None] * (ncols - len(rc))
        rl = rl + [""] * (ncols - len(rl))
        cells += rc
        labels += rl
        rnames.append(name)
    title = f"{op}  [{s['family']} {s['kind']}]"
    return grid(cells, labels, cols=ncols, cell=px, title=title, notes=s["doc"], row_labels=rnames)


# ---------------------------------------------------------------------------
# Showcase modules


def module(family: str) -> ModuleType | None:
    """Imports ``sheets/<family>.py`` (or returns None when there is none)."""
    path = SHEETS_DIR / f"{family}.py"
    if not path.is_file():
        return None
    key = f"_doodla_sheet_{family}"
    if key in sys.modules:
        return sys.modules[key]
    if str(SHEETS_DIR) not in sys.path:
        sys.path.insert(0, str(SHEETS_DIR))  # so modules can import _common
    spec_ = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec_)
    sys.modules[key] = mod
    spec_.loader.exec_module(mod)
    return mod


def _callable_without_args(fn) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return all(p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params)


def showcase(family: str, out: str | Path | None = None) -> list[Path]:
    """Renders the showcase for ``sheets/<family>.py`` and returns the sheets it
    wrote. A module whose ``sheet()`` takes no arguments is saved to
    ``out/sheets/<family>.png``; a module that writes its own sheets from
    ``main()`` instead is run, and the ``out/sheets/<family>*.png`` it wrote are
    returned. A family without a showcase module returns an empty list."""
    mod = module(family)
    if mod is None:
        return []
    fn = getattr(mod, "sheet", None)
    if fn is not None and _callable_without_args(fn):
        result = fn()
        if isinstance(result, list):
            labels = [lab for lab, _ in result]
            result = grid([c for _, c in result], labels, title=getattr(mod, "TITLE", family))
        return [save(result, out or OUT_DIR / f"{family}.png")]
    main = getattr(mod, "main", None)
    if main is None:
        return []
    start = time.time() - 1
    argv = sys.argv
    sys.argv = [str(SHEETS_DIR / f"{family}.py")]  # scripts read their own arguments
    try:
        main([]) if not _callable_without_args(main) else main()
    finally:
        sys.argv = argv
    return sorted(p for p in OUT_DIR.glob(f"{family}*.png") if p.stat().st_mtime >= start)


def run(family: str = "all", sweeps: bool = True, ops: list[str] | None = None, verbose: bool = True) -> list[Path]:
    """Writes the showcase sheet and the sweep sheets for ``family`` (or every
    family) under ``out/sheets/``. Returns the paths written."""
    fams = families() if family == "all" else [family]
    written: list[Path] = []
    failures: list[str] = []
    skipped: list[str] = []
    for fam in fams:
        t0 = time.perf_counter()
        try:
            mod = module(fam)
            shown = showcase(fam)
        except Exception as e:  # noqa: BLE001 - one family's failure does not stop the rest
            print(f"showcase {fam}: {type(e).__name__}: {e}", file=sys.stderr)
            failures.append(f"{fam} showcase")
            mod, shown = None, []
        for p in shown:
            written.append(p)
            if verbose:
                print(f"{p.relative_to(ROOT)}  ({time.perf_counter() - t0:.1f} s)")
        if not sweeps:
            continue
        skip = set(getattr(mod, "SKIP_SWEEP", ()) if mod else ())
        for s in specs(fam):
            if s["name"] in skip or s["kind"] == "method" or (ops and s["name"] not in ops):
                continue
            t0 = time.perf_counter()
            try:
                sheet = sweep(s["name"], module=mod)
            except NotDrawable:
                continue
            except NeedsInput as e:
                skipped.append(str(e))
                continue
            except Exception as e:  # noqa: BLE001
                print(f"sweep {s['name']}: {type(e).__name__}: {e}", file=sys.stderr)
                failures.append(f"{fam} sweep {s['name']}")
                continue
            p = save(sheet, OUT_DIR / fam / f"sweep-{s['name'].replace('.', '-')}.png")
            written.append(p)
            if verbose:
                print(f"{p.relative_to(ROOT)}  ({time.perf_counter() - t0:.1f} s)")
    last_failures[:] = failures
    last_skipped[:] = skipped
    if skipped and verbose:
        print("no sweep (needs input):\n  " + "\n  ".join(skipped), file=sys.stderr)
    return written


#: What failed in the most recent ``run`` (showcases and sweeps), for the CLI.
last_failures: list[str] = []
#: Ops the most recent ``run`` could not sweep because they need real input.
last_skipped: list[str] = []
