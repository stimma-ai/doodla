"""Rendering programs to pixels.

``render(program, props, width=1024)`` runs a program on a fresh canvas at a
chosen density and returns an ``Image``: the composited pixels, each named layer,
facts about what was drawn, timings and warnings.
"""

from __future__ import annotations

import dis
import linecache
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from . import _measure as _facts, _native, _ops
from ._native import Layer
from .canvas import Canvas
from .program import Program, load_program

#: Long edge in pixels when no size is given.
DEFAULT_LONG_EDGE = 1024


class ProgramError(Exception):
    """An error raised inside a program, pointing at the program's own line."""

    def __init__(self, message: str, file: str | None = None, line: int | None = None):
        super().__init__(message)
        self.file = file
        self.line = line


class Image:
    """A rendered picture. ``.save(path)`` writes PNG (8 or 16 bit) or JPEG;
    ``.numpy()`` gives float RGBA; ``.facts``, ``.layers`` and ``.timings`` describe
    what was drawn. Also usable as a ``dd.Image`` prop value."""

    def __init__(self, layer: Layer, layers: dict[str, Layer] | None = None, facts: dict | None = None,
                 timings: dict | None = None, warnings: list[str] | None = None, program: Program | None = None,
                 props: dict | None = None, doc_size: tuple[float, float] | None = None):
        self.layer = layer
        self.layers = layers or {}
        self.facts = facts or {}
        self.timings = timings or {}
        self.warnings = warnings or []
        self.program = program
        self.props = props or {}
        self.doc_size = doc_size or tuple(layer.extent[2:])

    @property
    def width(self) -> int:
        """Width in pixels."""
        return self.layer.width

    @property
    def height(self) -> int:
        """Height in pixels."""
        return self.layer.height

    @property
    def size(self) -> tuple[int, int]:
        """``(width, height)`` in pixels."""
        return self.layer.size

    @property
    def density(self) -> float:
        """Pixels per document unit."""
        return self.layer.density

    def numpy(self, premultiplied: bool = False) -> np.ndarray:
        """Float32 RGBA pixels, shape ``(h, w, 4)``, sRGB, straight alpha unless
        ``premultiplied``."""
        return self.layer.numpy(premultiplied=premultiplied)

    def save(self, path: str | os.PathLike, bits: int = 8, dither: bool = True, quality: int = 92,
             background: Any = "white") -> Path:
        """Writes ``.png`` (``bits`` 8 or 16; 8-bit is dithered unless ``dither`` is
        false) or ``.jpg`` (``quality`` 1..100, transparency flattened onto
        ``background``). Returns the path."""
        return save_layer(self.layer, path, bits=bits, dither=dither, quality=quality, background=background)

    def look(self, **kwargs):
        """Inspection view; see ``doodla.look``."""
        from .look import look

        return look(self, **kwargs)

    def _repr_png_(self) -> bytes:
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "img.png"
            self.layer.save(str(p))
            return p.read_bytes()

    def __repr__(self) -> str:
        name = f" {self.program.name}" if self.program else ""
        return f"<doodla Image{name} {self.width}x{self.height} px, {len(self.layers)} layers>"


def save_layer(layer: Layer, path: str | os.PathLike, bits: int = 8, dither: bool = True, quality: int = 92,
               background: Any = "white") -> Path:
    """Writes a layer as PNG or JPEG by extension, creating folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".png":
        layer.save(str(path), bits=bits, dither=dither)
    elif ext in (".jpg", ".jpeg"):
        layer.save(str(path), quality=quality, dither=dither, background=background)
    else:
        raise ValueError(f"save() writes .png or .jpg files, not '{path.name}'")
    return path


class _Surface(Canvas):
    """The canvas a program draws on. Adds named layers and per-layer timing to
    whatever drawing surface ``Canvas`` provides."""

    def __init__(self, *args, **kwargs):  # Layer.__new__ takes the arguments
        pass

    # Document-unit size, as in p5 (``p.width``, ``p.height``).
    @property
    def width(self) -> float:
        return self._doc[0]

    @property
    def height(self) -> float:
        return self._doc[1]

    def layer(self, name: str, blend: str = "normal", opacity: float = 1.0) -> "_Surface":
        """A named layer the size of the canvas, composited over it in creation
        order with ``blend`` and ``opacity``. Asking for an existing name returns
        that layer."""
        state = self._state
        if name in state["layers"]:
            return state["layers"][name][0]
        if blend not in state["blend_modes"]:
            import difflib

            close = difflib.get_close_matches(blend, state["blend_modes"], n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"layer blend must be one of {', '.join(state['blend_modes'])}.{hint}")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"layer opacity must be between 0 and 1, got {opacity}")
        ex = self.extent
        g = _new_surface(ex[2], ex[3], self.density, state, name, doc=self._doc, origin=(ex[0], ex[1]))
        state["layers"][name] = (g, blend, float(opacity))
        return g

    def create_graphics(self, w: float, h: float) -> "_Surface":
        """An offscreen surface ``w x h`` document units at the canvas density. It is
        not composited automatically; draw it with ``p.image(g, x, y)``."""
        return _new_surface(w, h, self.density, self._state, None)

    createGraphics = create_graphics

    @property
    def seed(self) -> int:
        return self._state["seed"]

    @property
    def t(self) -> float:
        return self._state["t"]

    @property
    def inch(self) -> float:
        """Document units per inch."""
        return self._state["inch"]

    def __getattribute__(self, name: str):
        attr = object.__getattribute__(self, name)
        if name[:1] == "_" or not callable(attr) or isinstance(attr, type):
            return attr
        state = object.__getattribute__(self, "_state")
        key = object.__getattribute__(self, "_key")

        def timed(*args, **kwargs):
            if state["depth"]:
                return attr(*args, **kwargs)
            state["depth"] += 1
            t0 = time.perf_counter()
            try:
                return attr(*args, **kwargs)
            finally:
                state["depth"] -= 1
                state["time"][key] = state["time"].get(key, 0.0) + time.perf_counter() - t0

        return timed


def _new_surface(w: float, h: float, density: float, state: dict, key: str | None,
                 doc: tuple[float, float] | None = None, origin: tuple[float, float] | None = None) -> _Surface:
    s = _Surface(w, h, density=density)
    if origin is not None and origin != (0.0, 0.0):
        _native.set_origin(s, *origin)
    object.__setattr__(s, "_state", state)
    object.__setattr__(s, "_key", key if key is not None else "(offscreen)")
    object.__setattr__(s, "_doc", doc or (float(w), float(h)))
    return s


#: Extra pixels rendered around a region so ops that spread (blur, glow) see what
#: lies just outside it.
REGION_MARGIN = 64


def _on_grid(layer: Layer, x: float, y: float, w: int, h: int, d: float) -> Layer:
    """``layer`` on the ``w x h`` pixel grid whose top-left is document ``(x, y)``.
    Ops such as frames and shadows move a layer's origin, so layers are matched by
    document position, never by pixel index."""
    ex = layer.extent
    dx, dy = round((ex[0] - x) * d), round((ex[1] - y) * d)
    if (dx, dy) == (0, 0) and (layer.width, layer.height) == (w, h):
        return layer
    out = Layer(w / d, h / d, d)
    _native.set_origin(out, x, y)
    _native.composite(out, layer, "normal", 1.0, dx, dy)
    return out


def _resolve_density(prog: Program, width, height, dpi, density) -> float:
    given = [x for x in (width, height, dpi, density) if x is not None]
    if len(given) > 1 and not (width is not None and height is not None and len(given) == 2):
        raise ValueError("give one of width=, height=, dpi= or density=")
    if density is not None:
        return float(density)
    if dpi is not None:
        return float(dpi) / prog.inch
    if width is not None and height is not None:
        return min(float(width) / prog.width, float(height) / prog.height)
    if width is not None:
        return float(width) / prog.width
    if height is not None:
        return float(height) / prog.height
    return DEFAULT_LONG_EDGE / max(prog.width, prog.height)


def _program_error(e: BaseException, prog: Program) -> ProgramError | None:
    """A ProgramError naming the deepest line of the program's own file in the
    traceback, or None when the program's file is not on the stack."""
    target = os.path.abspath(prog.file)
    hit = None
    for frame in traceback.extract_tb(e.__traceback__):
        if os.path.abspath(frame.filename) == target:
            hit = frame
    if hit is None:
        return None
    src = (hit.line or linecache.getline(hit.filename, hit.lineno)).strip()
    shown = os.path.relpath(hit.filename) if not os.path.relpath(hit.filename).startswith("..") else hit.filename
    msg = f"{shown}:{hit.lineno} in {hit.name}: {type(e).__name__}: {e}"
    if src:
        msg += f"\n    {src}"
    return ProgramError(msg, hit.filename, hit.lineno)


def _reads(code, name: str) -> bool:
    """Whether bytecode (including nested functions) ever loads ``name``."""
    for ins in dis.get_instructions(code):
        if ins.opname.startswith("LOAD") and (ins.argval == name or (isinstance(ins.argval, tuple) and name in ins.argval)):
            return True
    return any(_reads(c, name) for c in code.co_consts if hasattr(c, "co_code"))


def _unused_props(prog: Program) -> list[str]:
    code = prog.fn.__code__
    if code.co_flags & inspect_VARKW:
        return []
    out = []
    for e in prog.schema:
        if e.get("implicit") or e["name"] in ("seed", "t"):
            continue
        if not _reads(code, e["name"]):
            out.append(e["name"])
    return out


inspect_VARKW = 0x08


def render(program: Program | str | os.PathLike, props: dict | None = None, *, width: int | None = None,
           height: int | None = None, dpi: float | None = None, density: float | None = None,
           seed: int | None = None, t: float = 0.0, region: tuple | None = None, only: str | None = None,
           facts: bool = True) -> Image:
    """Renders a program (or a path ``"card.py"`` / ``"card.py:name"``) and returns
    an ``Image``.

    Size: ``width=`` and/or ``height=`` in pixels, ``dpi=``, or ``density=``
    (pixels per document unit); by default the long edge is 1024 pixels.
    ``seed`` and ``t`` override the props of those names. ``region=(x, y, w, h)``
    in document units renders only that rectangle (plus a small margin, so blurs
    near its edge match the full render). ``only="name"`` returns one named
    layer alone, on transparency. ``facts=False`` skips measuring.
    """
    t_start = time.perf_counter()
    prog = load_program(program)
    d = _resolve_density(prog, width, height, dpi, density)
    if not d > 0:
        raise ValueError("density must be positive")
    values = prog.resolve(props, seed=seed, t=t)
    state: dict[str, Any] = {"layers": {}, "time": {}, "depth": 0, "seed": values["seed"], "t": values["t"],
                             "inch": prog.inch, "blend_modes": list(_native.blend_modes())}
    crop_px = None
    if region is None:
        canvas = _new_surface(prog.width, prog.height, d, state, "canvas")
    else:
        x, y, w, h = (float(v) for v in region)
        if not (w > 0 and h > 0):
            raise ValueError("region needs a positive width and height: (x, y, w, h) in document units")
        full_w, full_h = round(prog.width * d), round(prog.height * d)
        rx0, ry0 = max(0, int(np.floor(x * d))), max(0, int(np.floor(y * d)))
        rx1, ry1 = min(full_w, int(np.ceil((x + w) * d))), min(full_h, int(np.ceil((y + h) * d)))
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(f"region {tuple(region)} lies outside the {prog.width:g} x {prog.height:g} document")
        fx0, fy0 = max(0, rx0 - REGION_MARGIN), max(0, ry0 - REGION_MARGIN)
        fx1, fy1 = min(full_w, rx1 + REGION_MARGIN), min(full_h, ry1 + REGION_MARGIN)
        canvas = _new_surface((fx1 - fx0) / d, (fy1 - fy0) / d, d, state, "canvas", doc=prog.size,
                              origin=(fx0 / d, fy0 / d))
        crop_px = (rx0 / d, ry0 / d, rx1 - rx0, ry1 - ry0)
    for verb in ("random_seed", "noise_seed"):
        fn = getattr(Canvas, verb, None)
        if fn is not None:
            fn(canvas, values["seed"])
    import inspect

    sig = inspect.signature(prog.fn)
    accepts_any = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
    call_args = {k: v for k, v in values.items() if accepts_any or k in sig.parameters}
    token = _ops.ENV.set({"_seed": int(values["seed"]), "_inch": float(prog.inch), "_like": canvas,
                          "_canvas": (0.0, 0.0, float(prog.width), float(prog.height))})
    t0 = time.perf_counter()
    try:
        prog.fn(canvas, **call_args)
    except ProgramError:
        raise
    except Exception as e:  # noqa: BLE001 - re-raised pointing at the program's line
        err = _program_error(e, prog)
        if err is None:
            raise
        raise err from e
    finally:
        _ops.ENV.reset(token)
    t_program = time.perf_counter() - t0

    t0 = time.perf_counter()
    named = {name: g for name, (g, _, _) in state["layers"].items()}
    if only is not None:
        if only not in named:
            import difflib

            close = difflib.get_close_matches(only, list(named), n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"no layer named '{only}'.{hint} Layers: {', '.join(named) or 'none'}")
        cx, cy = canvas.extent[:2]
        out = Layer.copy(_on_grid(named[only], cx, cy, canvas.width, canvas.height, d))
    elif named:
        out = Layer.copy(canvas)
        ox, oy = out.extent[:2]
        for g, blend, opacity in state["layers"].values():
            gx, gy = g.extent[:2]
            _native.composite(out, g, blend, opacity, round((gx - ox) * d), round((gy - oy) * d))
    else:
        out = Layer.copy(canvas)
    t_composite = time.perf_counter() - t0

    warnings = [f"prop '{n}' is never used by the program" for n in _unused_props(prog)]
    layers_out = {name: Layer.copy(g) for name, g in named.items()}
    if crop_px is not None:
        out = _on_grid(out, *crop_px, d)
        layers_out = {n: _on_grid(g, *crop_px, d) for n, g in layers_out.items()}
    else:
        ox, oy = out.extent[:2]
        layers_out = {n: _on_grid(g, ox, oy, out.width, out.height, d) for n, g in layers_out.items()}

    t0 = time.perf_counter()
    facts_out: dict[str, Any] = {}
    if facts:
        facts_out = _facts.collect(out, {} if only else layers_out, prog.size)
        for name, f in facts_out["layers"].items():
            if f.get("empty"):
                warnings.append(f"layer '{name}' drew nothing")
        if facts_out["canvas"].get("empty") and not named:
            warnings.append("the program drew nothing")
    t_facts = time.perf_counter() - t0

    timings = {
        "program_ms": round(t_program * 1000, 2),
        "layers_ms": {k: round(v * 1000, 2) for k, v in state["time"].items()},
        "composite_ms": round(t_composite * 1000, 2),
        "facts_ms": round(t_facts * 1000, 2),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
    }
    if facts:
        facts_out["timings"] = timings
        facts_out["warnings"] = warnings
    return Image(out, layers_out, facts_out, timings, warnings, prog, values, prog.size)
