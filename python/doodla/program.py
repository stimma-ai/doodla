"""Programs and props.

A program is a function decorated with ``@dd.program(size)``. Its first parameter
is the canvas ``p``; its other keyword parameters, with annotations and defaults,
are its **props**::

    @dd.program(size=("5in", "7in"))
    def card(p, title: str = "Hello", ink: dd.Color = "#1b1b3a",
             margin: float = dd.prop(36, min=0, max=200, doc="Space at the edges."),
             seed: int = 7, t: float = 0.0):
        ...

Prop types: ``str``, ``int``, ``float``, ``bool``, ``dd.Color``, ``dd.Image``,
and lists of those. A ``dd.Color`` prop arrives as a ``dd.Color`` value (the same
class ``p.color()`` returns), whether it was given as a name, hex string, gray
number or ``(r, g, b[, a])``. ``seed`` and ``t`` are always available, declared or not.
``dd.props(card)`` returns the schema as plain data.
"""

from __future__ import annotations

import difflib
import functools
import importlib.util
import inspect
import json
import re
import sys
import typing
from pathlib import Path
from typing import Any

from ._native import Layer, load_image, parse_color
from .families.vector import Color  # noqa: F401 - one class: the color prop type and p.color()'s value

POINTS_PER_INCH = 72.0
_UNITS = {"in": 72.0, "mm": 72.0 / 25.4, "cm": 72.0 / 2.54, "pt": 1.0, "pc": 12.0}
#: Named paper sizes in points (portrait).
PAPER = {
    "a3": (841.89, 1190.55),
    "a4": (595.28, 841.89),
    "a5": (419.53, 595.28),
    "a6": (297.64, 419.53),
    "letter": (612.0, 792.0),
    "legal": (612.0, 1008.0),
    "tabloid": (792.0, 1224.0),
}


class Prop:
    """A prop default with limits and documentation; see ``prop``."""

    __slots__ = ("default", "min", "max", "choices", "doc")

    def __init__(self, default, min=None, max=None, choices=None, doc=""):  # noqa: A002
        self.default = default
        self.min = min
        self.max = max
        self.choices = list(choices) if choices is not None else None
        self.doc = doc

    def __repr__(self) -> str:
        return f"dd.prop({self.default!r})"


def prop(default: Any, *, min: float | None = None, max: float | None = None,  # noqa: A002
         choices: list | None = None, doc: str = "") -> Any:
    """A prop default with limits: ``margin: float = dd.prop(36, min=0, max=200,
    doc="Space at the edges.")``. ``choices`` restricts the value to a list."""
    return Prop(default, min=min, max=max, choices=choices, doc=doc)


def parse_length(v: Any) -> tuple[float, bool]:
    """A length as ``(value, is_physical)``. Numbers are document units; strings
    with ``in``, ``mm``, ``cm``, ``pt`` or ``pc`` are converted to points."""
    if isinstance(v, (int, float)):
        return float(v), False
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-z]*)\s*", str(v).lower())
    if not m:
        raise ValueError(f"cannot read the length {v!r}; use a number or a string like '5in' or '210mm'")
    num, unit = float(m.group(1)), m.group(2)
    if unit in ("", "u", "units"):
        return num, False
    if unit not in _UNITS:
        raise ValueError(f"unknown unit '{unit}' in {v!r}; use in, mm, cm, pt or pc")
    return num * _UNITS[unit], True


def parse_size(size: Any) -> tuple[float, float, bool]:
    """``(width, height, physical)`` from a size: ``1000``, ``(1000, 1400)``,
    ``("5in", "7in")``, ``"210mm"`` (square) or a paper name (``"a5"``,
    ``"letter"``; add ``" landscape"`` to turn it)."""
    if isinstance(size, str):
        key = size.lower().strip()
        land = key.endswith(" landscape")
        key = key.removesuffix(" landscape").strip()
        if key in PAPER:
            w, h = PAPER[key]
            return (h, w, True) if land else (w, h, True)
        if "x" in key:
            size = tuple(key.split("x"))
        else:
            size = (size, size)
    if isinstance(size, (int, float)):
        size = (size, size)
    try:
        w, h = size
    except (TypeError, ValueError):
        raise ValueError(f"size must be a number, a (width, height) pair or a paper name, not {size!r}") from None
    (w, pw), (h, ph) = parse_length(w), parse_length(h)
    if not (w > 0 and h > 0):
        raise ValueError(f"size must be positive, got {size!r}")
    return w, h, pw or ph


#: Default bleed (art past the trim, cut away by the printer) and safe margin (kept
#: clear inside the trim): an eighth of an inch, about 3 mm.
DEFAULT_BLEED = "0.125in"
DEFAULT_SAFE = "0.125in"


def to_units(v: Any, inch: float, what: str = "length") -> float:
    """A length in document units: a number is already in document units; a string
    such as ``"0.125in"`` or ``"3mm"`` is converted through ``inch`` (document units per
    inch). Must not be negative."""
    if isinstance(v, bool):
        raise ValueError(f"{what} must be a length such as 0.125in or 3mm, not {v!r}")
    num, physical = parse_length(v)
    out = num / POINTS_PER_INCH * inch if physical else num
    if not (out >= 0 and out == out and out != float("inf")):
        raise ValueError(f"{what} must be a finite length of zero or more, got {v!r}")
    return float(out)


_SCALARS = {str: "str", int: "int", float: "float", bool: "bool"}


def _type_name(ann: Any) -> str:
    """The schema name of an annotation: str, int, float, bool, color, image,
    list[...], or any."""
    if ann is inspect.Parameter.empty or ann is Any:
        return "any"
    if isinstance(ann, str):
        a = ann.replace("doodla.", "").replace("dd.", "").strip()
        m = re.fullmatch(r"(?:list|List|typing\.List)\[(.+)\]", a)
        if m:
            return f"list[{_type_name(m.group(1))}]"
        return {"Color": "color", "Image": "image", "Layer": "image"}.get(a, a if a in _SCALARS.values() else "any")
    if ann in _SCALARS:
        return _SCALARS[ann]
    if ann is Color:
        return "color"
    if isinstance(ann, type) and ann.__name__ in ("Image", "Layer") or ann is Layer:
        return "image"
    origin = typing.get_origin(ann)
    if origin in (list, tuple):
        args = typing.get_args(ann)
        return f"list[{_type_name(args[0]) if args else 'any'}]"
    return "any"


def _infer_type(default: Any) -> str:
    for t, n in _SCALARS.items():
        if type(default) is t:
            return n
    if isinstance(default, list):
        return f"list[{_infer_type(default[0]) if default else 'any'}]"
    return "any"


def _jsonable(v: Any) -> Any:
    if isinstance(v, tuple):
        return list(v)
    try:
        json.dumps(v)
        return v
    except TypeError:
        return repr(v)


class Program:
    """A drawing program: a function of a canvas and props, with a document size.
    Call ``dd.render(program, ...)`` to get pixels."""

    def __init__(self, fn, size, inch: float | None = None, safe: Any = None):
        self.fn = fn
        self.name = fn.__name__
        self.size_spec = size
        w, h, physical = parse_size(size)
        self.width, self.height = w, h
        #: Whether the document has a real-world size (a size in inches, millimeters or
        #: points, or an explicit ``inch=``), so its renders carry a print resolution.
        self.physical = bool(physical or inch is not None)
        if inch is not None:
            self.inch = float(parse_length(inch)[0]) if isinstance(inch, str) else float(inch)
        else:
            self.inch = POINTS_PER_INCH if physical else max(w, h) / 10.0
        #: Margin inside the trim that text and key art should stay within when the
        #: piece is printed and cut, in document units (default 0.125 in).
        if safe is None:
            # The default never takes more than a quarter of a narrow document.
            self.safe = min(to_units(DEFAULT_SAFE, self.inch), min(w, h) / 4)
        else:
            self.safe = to_units(safe, self.inch, "safe")
        if not self.safe < min(w, h) / 2:
            raise ValueError(f"safe margin {safe!r} leaves no room inside a {w:g} x {h:g} document")
        self.file = inspect.getsourcefile(fn) or "<program>"
        self.schema = _schema(fn)
        sig = inspect.signature(fn)
        self._param_names = frozenset(sig.parameters)
        self._accepts_any = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        self._schema_by_name = {e["name"]: e for e in self.schema}
        self._defaults = {e["name"]: e["default"] for e in self.schema}
        self._required = tuple(e["name"] for e in self.schema if e["required"])
        self._coerce_defaults = tuple(
            e for e in self.schema
            if e["default"] is not None and (
                e["type"] in ("image", "color")
                or (e["type"] in ("list[image]", "list[color]") and isinstance(e["default"], list))
            )
        )
        self._unused_props_cache: list[str] | None = None
        functools.update_wrapper(self, fn)

    @property
    def size(self) -> tuple[float, float]:
        """``(width, height)`` in document units."""
        return (self.width, self.height)

    def __call__(self, p, **props):
        return self.fn(p, **props)

    def __repr__(self) -> str:
        return f"<doodla program {self.name} {self.width:g} x {self.height:g}>"

    def render(self, props: dict | None = None, **kwargs):
        """Shorthand for ``dd.render(self, props, ...)``."""
        from .render import render

        return render(self, props, **kwargs)

    def render_frames(self, times, props: dict | None = None, **kwargs):
        """Shorthand for ``dd.render_frames(self, times, props, ...)``."""
        from .render import render_frames

        return render_frames(self, times, props, **kwargs)

    def props(self) -> list[dict]:
        """The props schema as plain data."""
        return [{k: (_jsonable(v) if k == "default" else v) for k, v in e.items() if k != "implicit"}
                for e in self.schema]

    def resolve(self, props: dict | None, seed: int | None = None, t: float | None = None) -> dict:
        """Prop values for a render: defaults overridden by ``props`` (checked and
        converted), plus ``seed`` and ``t`` when given. A required prop (one without a
        default) must be in ``props``."""
        by_name = self._schema_by_name
        values = self._defaults.copy()
        if self._required:
            given = props or ()
            missing = [m for m in self._required if m not in given]
            if missing:
                raise TypeError(f"{self.name} needs the prop{'s' if len(missing) > 1 else ''} "
                                f"{', '.join(repr(m) for m in missing)}, which {'have' if len(missing) > 1 else 'has'} "
                                f"no default")
        if props:
            for k, v in props.items():
                if k not in by_name:
                    close = difflib.get_close_matches(k, list(by_name), n=1)
                    hint = f" Did you mean '{close[0]}'?" if close else ""
                    raise TypeError(f"{self.name} has no prop '{k}'.{hint} Props: {', '.join(by_name)}")
                values[k] = coerce(by_name[k], v)
        if seed is not None:
            values["seed"] = int(seed)
        if t is not None:
            values["t"] = float(t)
        if self._coerce_defaults:
            given = props or ()
            for e in self._coerce_defaults:
                if e["name"] not in given:
                    values[e["name"]] = coerce(e, values[e["name"]])
        return values


def _schema(fn) -> list[dict]:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if not params:
        raise TypeError(f"program {fn.__name__} must take the canvas as its first parameter")
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # noqa: BLE001 - unresolved string annotations are parsed by name
        hints = {}
    out = []
    for prm in params[1:]:
        if prm.kind in (prm.VAR_POSITIONAL, prm.VAR_KEYWORD):
            continue
        default = prm.default
        entry = {"name": prm.name, "type": "any", "default": None, "required": default is prm.empty,
                 "min": None, "max": None, "choices": None, "doc": ""}
        if isinstance(default, Prop):
            entry.update(min=default.min, max=default.max, choices=default.choices, doc=default.doc)
            default = default.default
        entry["default"] = None if default is prm.empty else default
        ann = hints.get(prm.name, prm.annotation)
        entry["type"] = _type_name(ann) if ann is not prm.empty else _infer_type(entry["default"])
        out.append(entry)
    names = {e["name"] for e in out}
    if "seed" not in names:
        out.append({"name": "seed", "type": "int", "default": 0, "required": False, "min": None, "max": None,
                    "choices": None, "doc": "Random seed for everything random in the program.", "implicit": True})
    if "t" not in names:
        out.append({"name": "t", "type": "float", "default": 0.0, "required": False, "min": None, "max": None,
                    "choices": None, "doc": "Time in seconds, for animation.", "implicit": True})
    for e in out:
        if e["name"] == "seed" and not e["doc"]:
            e["doc"] = "Random seed for everything random in the program."
        if e["name"] == "t" and not e["doc"]:
            e["doc"] = "Time in seconds, for animation."
    return out


def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n", ""):
        return False
    raise ValueError(f"expected true or false, got {v!r}")


def _coerce_one(kind: str, v: Any, name: str) -> Any:
    if kind == "str":
        return v if isinstance(v, str) else str(v)
    if kind == "int":
        if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
            raise ValueError(f"prop '{name}' expects a whole number, got {v!r}")
        return int(v) if not isinstance(v, str) else int(v.strip())
    if kind == "float":
        return float(v)
    if kind == "bool":
        return _parse_bool(v)
    if kind == "color":
        if isinstance(v, Color):
            return v
        if isinstance(v, str) and "," in v:
            v = tuple(float(x) for x in v.split(","))
        return Color(*parse_color(v))
    if kind == "image":
        if isinstance(v, Layer):
            return v
        if hasattr(v, "layer") and isinstance(getattr(v, "layer"), Layer):
            return v.layer
        if isinstance(v, (str, Path)):
            return load_image(str(v))
        if v is None:
            return None
        import numpy as np

        return Layer.from_numpy(np.asarray(v))
    return v


def coerce(entry: dict, v: Any) -> Any:
    """Checks and converts a prop value (also from command-line strings)."""
    kind, name = entry["type"], entry["name"]
    try:
        if kind.startswith("list["):
            inner = kind[5:-1]
            if isinstance(v, str):
                s = v.strip()
                v = json.loads(s) if s.startswith("[") else [x for x in s.split(",") if x.strip()] if s else []
            out = [_coerce_one(inner, x, name) for x in v]
        else:
            out = _coerce_one(kind, v, name)
    except (TypeError, ValueError) as e:
        raise ValueError(f"prop '{name}' ({kind}): {e}") from None
    if entry.get("choices") is not None and out not in entry["choices"]:
        close = difflib.get_close_matches(str(out), [str(c) for c in entry["choices"]], n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise ValueError(f"prop '{name}' must be one of {entry['choices']}, got {out!r}.{hint}")
    lo, hi = entry.get("min"), entry.get("max")
    if isinstance(out, (int, float)) and not isinstance(out, bool):
        if (lo is not None and out < lo) or (hi is not None and out > hi):
            raise ValueError(f"prop '{name}' must be between {lo} and {hi}, got {out!r}")
    return out


def program(size: Any = (1000, 1000), inch: float | str | None = None, safe: Any = None):
    """Marks a drawing program. ``size`` is in document units (``(1000, 1400)``) or
    physical (``("5in", "7in")``, ``"210mm"``, ``"a5"``), which sets the unit to
    points. ``inch`` is document units per inch (default: 72 for physical sizes,
    otherwise a tenth of the long edge). ``safe`` is the margin inside the trim that
    text and key art stay within for printing (default ``"0.125in"``; a number is in
    document units); the program reads it as ``p.safe_box``."""
    if callable(size) and not isinstance(size, (str, tuple, list)):
        return Program(size, (1000, 1000), inch, safe)

    def wrap(fn) -> Program:
        return Program(fn, size, inch, safe)

    return wrap


def props(prog: Program | str | Path) -> list[dict]:
    """A program's props as plain data: name, type, default, required, min, max,
    choices and doc for each, including ``seed`` and ``t``."""
    return load_program(prog).props()


def load_program(target: Program | str | Path) -> Program:
    """A program from a Program, a path ``"card.py"`` or ``"card.py:name"``. A file
    with several programs needs the ``:name``, unless one is called ``main``."""
    if isinstance(target, Program):
        return target
    if callable(target):
        return Program(target, (1000, 1000))
    text = str(target)
    name = None
    if ":" in text and not Path(text).exists():
        text, name = text.rsplit(":", 1)
    path = Path(text)
    if not path.is_file():
        raise FileNotFoundError(f"no program file '{text}'")
    mod_name = f"_doodla_program_{abs(hash(str(path.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    found = {k: v for k, v in vars(mod).items() if isinstance(v, Program)}
    if name:
        if name not in found:
            raise ValueError(f"{path.name} has no program '{name}'; it has {', '.join(found) or 'none'}")
        return found[name]
    if not found:
        raise ValueError(f"{path.name} defines no @dd.program")
    if len(found) == 1:
        return next(iter(found.values()))
    if "main" in found:
        return found["main"]
    raise ValueError(f"{path.name} has several programs ({', '.join(found)}); pick one with {path.name}:<name>")
