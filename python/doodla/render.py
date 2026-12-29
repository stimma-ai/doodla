"""Rendering programs to pixels.

``render(program, props, width=1024)`` runs a program on a fresh canvas at a
chosen density and returns an ``Image``: the composited pixels, each named layer,
facts about what was drawn, timings and warnings.
"""

from __future__ import annotations

import dis
import linecache
import math
import os
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from . import _facts_text, _measure as _facts, _native, _ops, _print_facts
from ._native import Layer
from .canvas import Canvas
from .program import Program, load_program

#: Long edge in pixels when no size is given.
DEFAULT_LONG_EDGE = 1024

#: Valid blend mode names, cached once from the native core.
_BLEND_MODES = tuple(_native.blend_modes())
_BLEND_MODES_SET = frozenset(_BLEND_MODES)

#: Output formats accepted by ``render_frames``.
_FRAME_FORMATS = ("rgba_premul", "rgba", "numpy_premul", "numpy", "image")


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
                 props: dict | None = None, doc_size: tuple[float, float] | None = None,
                 dpi: float | None = None, bleed: float = 0.0):
        self.layer = layer
        #: How far (document units) the picture reaches past the trim on every side:
        #: the bleed of a print-shop render (``render(..., bleed=...)``), else 0.
        self.bleed = bleed
        #: Print resolution in pixels per inch when the render has a physical size (a
        #: ``dpi=`` or a document sized in inches, millimeters or points), else None.
        #: ``save()`` writes it into the file.
        self.dpi = dpi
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

    @property
    def origin(self) -> tuple[float, float]:
        """Document position of the top-left pixel: ``(0, 0)`` for a full render,
        the region's corner for ``region=``, and possibly negative with ``expand=True``."""
        return tuple(self.layer.extent[:2])

    @property
    def trim(self) -> tuple[int, int, int, int]:
        """The finished piece inside the picture, ``(x, y, w, h)`` in pixels: the whole
        picture unless it was rendered with a bleed."""
        d = self.layer.density
        x, y = round(-self.origin[0] * d), round(-self.origin[1] * d)
        if not self.bleed:
            return (0, 0, self.width, self.height)
        return (x, y, self.width - 2 * x, self.height - 2 * y)

    def numpy(self, premultiplied: bool = False) -> np.ndarray:
        """Float32 RGBA pixels, shape ``(h, w, 4)``, sRGB, straight alpha unless
        ``premultiplied``."""
        return self.layer.numpy(premultiplied=premultiplied)

    def rgba_bytes(self, premultiplied: bool = False, dither: bool = False) -> bytes:
        """Packed 8-bit sRGB RGBA bytes (``width * height * 4``), straight alpha
        unless ``premultiplied``. Set ``dither=True`` to blue-noise dither smooth
        gradients."""
        return self.layer.rgba_bytes(premultiplied=premultiplied, dither=dither)

    def save(self, path: str | os.PathLike, bits: int = 8, dither: bool = True, quality: int = 92,
             background: Any = "white", dpi: float | None = None) -> Path:
        """Writes ``.png`` (``bits`` 8 or 16; 8-bit is dithered unless ``dither`` is
        false) or ``.jpg`` (``quality`` 1..100, transparency flattened onto
        ``background``). The file records the print resolution (``dpi``, default the
        render's own ``image.dpi``) so layout and print software open it at its real
        size. Returns the path."""
        return save_layer(self.layer, path, bits=bits, dither=dither, quality=quality, background=background,
                          dpi=self.dpi if dpi is None else dpi)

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
               background: Any = "white", dpi: float | None = None) -> Path:
    """Writes a layer as PNG or JPEG by extension, creating folders; ``dpi`` records
    the print resolution in the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".png":
        layer.save(str(path), bits=bits, dither=dither, dpi=dpi)
    elif ext in (".jpg", ".jpeg"):
        layer.save(str(path), quality=quality, dither=dither, background=background, dpi=dpi)
    else:
        raise ValueError(f"save() writes .png or .jpg files, not '{path.name}'")
    return path


#: Canvas verbs that read back pixels already drawn. On a region render they would see
#: only the region, so a program that calls them renders the whole document instead.
_READS_PIXELS = frozenset({"get", "load_pixels", "loadPixels", "pixels", "numpy", "_get_pixel", "save"})


class _BaseSurface(Canvas):
    """The canvas a program draws on without per-verb timing overhead."""

    def __init__(self, *args, **kwargs):  # Layer.__new__ takes the arguments
        pass

    # Document-unit size, as in p5 (``p.width``, ``p.height``).
    @property
    def width(self) -> float:
        return self._doc[0]

    @property
    def height(self) -> float:
        return self._doc[1]

    def layer(self, name: str, blend: str = "normal", opacity: float = 1.0) -> "_BaseSurface":
        """A named layer the size of the canvas, composited over it in creation
        order with ``blend`` and ``opacity``. Asking for an existing name returns
        that layer."""
        state = self._state
        if name in state["layers"]:
            return state["layers"][name][0]
        if blend not in _BLEND_MODES_SET:
            import difflib

            close = difflib.get_close_matches(blend, _BLEND_MODES, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"layer blend must be one of {', '.join(_BLEND_MODES)}.{hint}")
        if not 0.0 <= opacity <= 1.0:
            raise ValueError(f"layer opacity must be between 0 and 1, got {opacity}")
        ex = self.extent
        pool = state.get("layer_pool")
        reused = pool.pop(name, None) if pool is not None else None
        if reused is not None:
            _reset_surface(reused, ex[2], ex[3], self.density, state, name, doc=self._doc,
                           origin=(ex[0], ex[1]), document=getattr(self, "_document", None))
            g = reused
        else:
            g = _new_surface(ex[2], ex[3], self.density, state, name, doc=self._doc, origin=(ex[0], ex[1]),
                             document=getattr(self, "_document", None), timed=state["timed"])
        state["layers"][name] = (g, blend, float(opacity))
        return g

    def create_graphics(self, w: float, h: float) -> "_BaseSurface":
        """An offscreen surface ``w x h`` document units at the canvas density. It is
        not composited automatically; draw it with ``p.image(g, x, y)``."""
        state = self._state
        state["offscreen"] = state.get("offscreen", 0) + 1
        return _new_surface(w, h, self.density, state, None, seed_key=f"(offscreen {state['offscreen']})",
                            timed=state["timed"])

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

    @property
    def trim_box(self) -> tuple[float, float, float, float]:
        """The finished piece, ``(x, y, w, h)`` in document units: ``(0, 0, width,
        height)``. A printer cuts along its edges."""
        return (0.0, 0.0, float(self._doc[0]), float(self._doc[1]))

    @property
    def bleed(self) -> float:
        """How far (document units) this render reaches past the trim on every side:
        0 for an ordinary render, the bleed for a print-shop render."""
        return self._state["bleed"]

    @property
    def bleed_box(self) -> tuple[float, float, float, float]:
        """The trim grown by the bleed, ``(x, y, w, h)``: fill this (not the trim) with
        anything meant to run off the edge of a printed piece, so no paper shows if the
        cut wanders. Equals ``trim_box`` when the render has no bleed;
        ``p.background()`` covers it either way."""
        b = self._state["bleed"]
        return (-b, -b, float(self._doc[0]) + 2 * b, float(self._doc[1]) + 2 * b)

    @property
    def safe_box(self) -> tuple[float, float, float, float]:
        """The trim shrunk by the safe margin (default 0.125 in), ``(x, y, w, h)``: keep
        text and key art inside it so the cut never clips them."""
        s = self._state["safe"]
        return (s, s, float(self._doc[0]) - 2 * s, float(self._doc[1]) - 2 * s)


class _Surface(_BaseSurface):
    """A program canvas with per-layer timing and region pixel-read tracking."""

    def __getattribute__(self, name: str):
        if name[:1] == "_" and name != "_get_pixel":
            return object.__getattribute__(self, name)
        state = object.__getattribute__(self, "_state")
        if state["region"] and name in _READS_PIXELS:
            state["reach"].append(float("inf"))
        attr = object.__getattribute__(self, name)
        if not callable(attr) or isinstance(attr, type):
            return attr
        key = object.__getattribute__(self, "_key")

        def timed(*args, **kwargs):
            if state["region"] and name == "image" and args and _is_region_surface(args[0], state):
                # Drawing a region-sized surface by its document size would stretch it.
                state["reach"].append(float("inf"))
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


def _is_region_surface(obj: Any, state: dict) -> bool:
    """Whether ``obj`` is this render's region-sized canvas or one of its named layers."""
    return isinstance(obj, _BaseSurface) and object.__getattribute__(obj, "_state") is state and \
        getattr(obj, "_document", None) is not None


def _surface_seed(seed: int, key: str) -> int:
    """The seed for a surface's ``random()`` and ``noise()``: the program seed for the
    canvas, and a stable mix of the seed and the layer's name for every other surface,
    so layers do not repeat each other's random numbers."""
    if key == "canvas":
        return seed
    return (int(seed) * 1_000_003 + zlib.crc32(key.encode())) % (1 << 31)


def _new_surface(w: float, h: float, density: float, state: dict, key: str | None,
                 doc: tuple[float, float] | None = None, origin: tuple[float, float] | None = None,
                 document: tuple | None = None, seed_key: str | None = None,
                 timed: bool = True) -> _BaseSurface:
    cls = _Surface if timed else _BaseSurface
    s = cls(w, h, density=density)
    if origin is not None and origin != (0.0, 0.0):
        _native.set_origin(s, *origin)
    object.__setattr__(s, "_state", state)
    object.__setattr__(s, "_key", key if key is not None else "(offscreen)")
    object.__setattr__(s, "_doc", doc or (float(w), float(h)))
    if document is not None:
        # The whole document this region surface is part of (read by background(image)).
        object.__setattr__(s, "_document", tuple(document))
    seed = _surface_seed(state["seed"], seed_key or key or "(offscreen)")
    Canvas.random_seed(s, seed)
    Canvas.noise_seed(s, seed)
    return s


def _reset_surface(s: _BaseSurface, w: float, h: float, density: float, state: dict, key: str | None,
                   doc: tuple[float, float] | None = None, origin: tuple[float, float] | None = None,
                   document: tuple | None = None, seed_key: str | None = None) -> None:
    """Resets a reusable surface for another frame without reallocating its pixels."""
    ox, oy = origin if origin is not None else (0.0, 0.0)
    s._reset_for_frame(w, h, density, ox, oy)
    s.__dict__.clear()
    s.__dict__["_state"] = state
    s.__dict__["_key"] = key if key is not None else "(offscreen)"
    s.__dict__["_doc"] = doc or (float(w), float(h))
    if document is not None:
        s.__dict__["_document"] = tuple(document)
    seed = _surface_seed(state["seed"], seed_key or key or "(offscreen)")
    Canvas.random_seed(s, seed)
    Canvas.noise_seed(s, seed)


def time_into(target: Any, call):
    """Runs ``call()`` and, inside a program render, adds its time to the named layer
    ``target`` draws into (when it is one), so per-layer timings include ops called
    with a layer as an argument, not only methods called on it."""
    state = getattr(target, "_state", None) if isinstance(target, _Surface) else None
    if state is None or state["depth"]:
        return call()
    key = object.__getattribute__(target, "_key")
    state["depth"] += 1
    t0 = time.perf_counter()
    try:
        return call()
    finally:
        state["depth"] -= 1
        state["time"][key] = state["time"].get(key, 0.0) + time.perf_counter() - t0


#: Pixels rendered around a region before the first pass. Ops declare how far they
#: read (their reach); when the program needs more, the region is rendered again with
#: enough margin, or the whole document is rendered and cropped.
REGION_MARGIN = 64


def _on_grid(layer: Layer, x: float, y: float, w: int, h: int, d: float) -> Layer:
    """``layer`` on the ``w x h`` pixel grid whose top-left is document ``(x, y)``,
    transparent where it does not reach. Ops such as frames and shadows grow a layer
    and move its origin, so layers are matched by document position, never by pixel
    index."""
    ex = layer.extent
    dx, dy = round((ex[0] - x) * d), round((ex[1] - y) * d)
    if (dx, dy) == (0, 0) and layer.size == (w, h):
        return layer
    out = Layer(w / d, h / d, d)
    _native.set_origin(out, x, y)
    _native.composite(out, layer, "normal", 1.0, dx, dy)
    return out


def _bounds_px(layers: list[Layer], d: float) -> tuple[int, int, int, int]:
    """The smallest rectangle of whole document pixels holding every layer:
    ``(x0, y0, x1, y1)`` in pixels from the document's top-left."""
    x0 = y0 = None
    x1 = y1 = 0
    for g in layers:
        gx, gy = round(g.extent[0] * d), round(g.extent[1] * d)
        x0 = gx if x0 is None else min(x0, gx)
        y0 = gy if y0 is None else min(y0, gy)
        pw, ph = g.size  # pixels: a surface's width and height are the document's
        x1, y1 = max(x1, gx + pw), max(y1, gy + ph)
    return x0 or 0, y0 or 0, x1, y1


def _px(v: float) -> int:
    """Pixels for a document length at a density, rounded like the native layers
    (halves up), at least one."""
    return max(1, int(math.floor(v + 0.5)))


def _resolve_density(prog: Program, width, height, dpi, density, long_edge=None) -> float:
    given = [x for x in (width, height, dpi, density, long_edge) if x is not None]
    if len(given) > 1 and not (width is not None and height is not None and len(given) == 2):
        raise ValueError("give one of long_edge=, width=, height=, dpi= or density=")
    if long_edge is not None:
        return float(long_edge) / max(prog.width, prog.height)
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
    cached = prog._unused_props_cache
    if cached is not None:
        return cached
    code = prog.fn.__code__
    if code.co_flags & inspect_VARKW:
        prog._unused_props_cache = []
        return []
    out = []
    for e in prog.schema:
        if e.get("implicit") or e["name"] in ("seed", "t"):
            continue
        if not _reads(code, e["name"]):
            out.append(e["name"])
    prog._unused_props_cache = out
    return out


inspect_VARKW = 0x08


def render(program: Program | str | os.PathLike, props: dict | None = None, *, width: int | None = None,
           height: int | None = None, dpi: float | None = None, density: float | None = None,
           long_edge: int | None = None, seed: int | None = None, t: float | None = None, region: tuple | None = None, only: str | None = None,
           expand: bool = False, facts: bool = True, bleed: Any = None) -> Image:
    """Renders a program (or a path ``"card.py"`` / ``"card.py:name"``) and returns
    an ``Image``.

    Size: ``long_edge=`` (pixels on the longer side, whatever the orientation),
    ``width=`` and/or ``height=`` in pixels, ``dpi=``, or ``density=`` (pixels per
    document unit); by default the long edge is 1024 pixels. A render with a
    physical size (``dpi=``, or a document sized in inches, mm or points) records
    its resolution as ``image.dpi``, and ``save()`` writes it into the file.
    ``seed`` and ``t``, when given, override the props of those names.
    ``region=(x, y, w, h)`` in document units renders only that rectangle, with
    exactly the pixels the same area of a full render has: ops that spread (blur,
    glow) get as much surrounding margin as they declare they need, and a program
    whose ops do not declare it is rendered whole and cropped. ``only="name"``
    returns one named layer alone, on transparency. ``facts=False`` skips measuring.

    The image is exactly the document rectangle (or the region): anything an op
    draws beyond it (a frame, a shadow, a sticker border that grows the canvas) is
    clipped. ``expand=True`` returns everything that was drawn, overflow included;
    then ``image.origin`` is the document position of its top-left corner (negative
    when it reaches above or left of the document).

    ``bleed=`` renders for a print shop: the picture grows past the trim by the bleed
    on every side (``True`` for 0.125 in, or a length such as ``"3mm"``; a number is
    in document units), so the printer can cut without leaving a paper edge. The
    program draws exactly as before (``p.width`` and ``p.height`` are still the
    trim); ``p.background()`` and anything else drawn past the edges fills the
    bleed, and ``p.bleed_box`` is the rectangle to fill. Where the art stops at the
    trim, the bleed repeats the trim's edge pixels and the facts say so.
    ``image.trim`` is the finished piece in pixels.
    """
    t_start = time.perf_counter()
    prog = load_program(program)
    d = _resolve_density(prog, width, height, dpi, density, long_edge)
    if not (d > 0 and math.isfinite(d)):
        raise ValueError(f"density must be a positive finite number, got {d}")
    values = prog.resolve(props, seed=seed, t=t)
    full_w, full_h = _px(prog.width * d), _px(prog.height * d)
    bleed_px = _bleed_px(prog, bleed, d)

    if expand and region is not None:
        raise ValueError("expand=True returns the whole drawing; it cannot be combined with region=")
    if bleed_px and (region is not None or expand):
        raise ValueError("bleed= renders the whole piece plus its bleed; it cannot be combined with "
                         f"{'region=' if region is not None else 'expand=True'}")
    crop_px = None
    passes = 0
    if bleed_px:
        canvas, state, t_program = _run(prog, values, d, (-bleed_px, -bleed_px, full_w + bleed_px,
                                                          full_h + bleed_px), facts, bleed=bleed_px / d)
    elif region is None:
        canvas, state, t_program = _run(prog, values, d, None, facts)
    else:
        x, y, w, h = (float(v) for v in region)
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (w > 0 and h > 0):
            raise ValueError("region needs finite numbers and a positive width and height: (x, y, w, h) in "
                             "document units")
        rx0, ry0 = max(0, math.floor(x * d)), max(0, math.floor(y * d))
        rx1, ry1 = min(full_w, math.ceil((x + w) * d)), min(full_h, math.ceil((y + h) * d))
        if rx1 <= rx0 or ry1 <= ry0:
            raise ValueError(f"region {tuple(region)} lies outside the {prog.width:g} x {prog.height:g} document")
        margin = REGION_MARGIN
        while True:
            passes += 1
            pad = (max(0, rx0 - margin), max(0, ry0 - margin), min(full_w, rx1 + margin), min(full_h, ry1 + margin))
            canvas, state, t_program = _run(prog, values, d, pad, facts)
            need = sum(state["reach"]) * d
            if pad == (0, 0, full_w, full_h) or need <= margin:
                break
            margin = max(full_w, full_h) if not math.isfinite(need) else int(math.ceil(need)) + 1
        crop_px = (rx0, ry0, rx1, ry1)

    t0 = time.perf_counter()
    named = {name: g for name, (g, _, _) in state["layers"].items()}
    if only is not None and only not in named:
        import difflib

        close = difflib.get_close_matches(only, list(named), n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise ValueError(f"no layer named '{only}'.{hint} Layers: {', '.join(named) or 'none'}")
    # The output grid in document pixels: the region, the document, or (expand) all ink.
    if crop_px is not None:
        gx0, gy0, gx1, gy1 = crop_px
    elif bleed_px:
        gx0, gy0, gx1, gy1 = -bleed_px, -bleed_px, full_w + bleed_px, full_h + bleed_px
    elif expand:
        gx0, gy0, gx1, gy1 = _bounds_px([canvas, *named.values()], d)
        gx0, gy0 = min(gx0, 0), min(gy0, 0)
        gx1, gy1 = max(gx1, full_w), max(gy1, full_h)
    else:
        gx0, gy0, gx1, gy1 = 0, 0, full_w, full_h
    grid = (gx0 / d, gy0 / d, gx1 - gx0, gy1 - gy0, d)
    trim_grid = (0.0, 0.0, full_w, full_h, d) if bleed_px else grid
    base = None
    if only is not None:
        layers_out = {name: _native.take_layer(_on_grid(g, *grid)) for name, g in named.items()}
        out = _native.share_layer(layers_out[only])
    else:
        if facts and named:
            base = _native.share_layer(_on_grid(canvas, *trim_grid))
            out = _native.share_layer(_on_grid(canvas, *grid))
        else:
            out = _native.take_layer(_on_grid(canvas, *grid))
        for g, blend, opacity in state["layers"].values():
            ex = g.extent
            _native.composite(out, g, blend, opacity, round((ex[0] - grid[0]) * d), round((ex[1] - grid[1]) * d))
        layers_out = {name: _native.take_layer(_on_grid(g, *grid)) for name, g in named.items()}
        if facts and not named:
            base = _on_grid(out, *trim_grid)
    t_composite = time.perf_counter() - t0

    warnings = [f"prop '{n}' is never used by the program" for n in _unused_props(prog)]
    warnings += state["warnings"]

    t0 = time.perf_counter()
    facts_out: dict[str, Any] = {}
    # Facts describe the finished piece: a bleed render is measured on its trim, so
    # its facts match an ordinary render's, and the bleed gets its own checks.
    seen = _on_grid(out, *trim_grid) if (facts or (bleed_px and only is None)) else out
    stopped = _print_facts.stops_at_trim(out, bleed_px) if bleed_px and only is None else None
    if facts:
        measured = {only: layers_out[only]} if only else layers_out
        if bleed_px:
            measured = {k: _on_grid(v, *trim_grid) for k, v in measured.items()}
        facts_out = _facts.collect(seen, measured, prog.size, base=base, region=crop_px is not None)
        for name, f in facts_out["layers"].items():
            if f.get("empty"):
                warnings.append(f"layer '{name}' drew nothing (or everything it drew is off the canvas)")
            elif f.get("touches") and not f.get("full_bleed") and crop_px is None:
                edges = f["touches"]
                warnings.append(f"layer '{name}' reaches the {' and '.join(edges)} edge{'s' if len(edges) > 1 else ''}"
                                f" of the canvas, so some of it may be cut off")
        if facts_out["canvas"].get("empty") and not named:
            warnings.append("the program drew nothing")
        facts_out["text"] = _facts_text.measure(state["text_runs"] or [], seen, prog.size, warnings,
                                                with_contrast=only is None)
        contrasts = [r["contrast"] for r in facts_out["text"] if "contrast" in r]
        if contrasts:
            facts_out["canvas"]["text_contrast_min"] = min(contrasts)
        if expand:
            facts_out["canvas"]["origin"] = [round(v, 4) for v in out.extent[:2]]
        if crop_px is None and (prog.physical or bleed_px):
            facts_out["print"] = _print_facts.collect(prog, facts_out, d, bleed_px, stopped, warnings)
    out = _print_facts.fill_bleed(out, bleed_px, stopped or {})
    t_facts = time.perf_counter() - t0

    timings = {
        "program_ms": round(t_program * 1000, 2),
        "layers_ms": {k: round(v * 1000, 2) for k, v in state["time"].items()},
        "composite_ms": round(t_composite * 1000, 2),
        "facts_ms": round(t_facts * 1000, 2),
        "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
    }
    if passes > 1:
        timings["region_passes"] = passes
    if facts:
        facts_out["timings"] = timings
        facts_out["warnings"] = warnings
    print_dpi = d * prog.inch if (dpi is not None or prog.physical) else None
    return Image(out, layers_out, facts_out, timings, warnings, prog, values, prog.size, dpi=print_dpi,
                 bleed=bleed_px / d if bleed_px else 0.0)


def _bleed_px(prog: Program, bleed: Any, d: float) -> int:
    """Whole pixels of bleed on each side for ``render(bleed=...)``: enough to cover
    the requested bleed (rounded up), 0 when there is none."""
    if bleed is None or bleed is False:
        return 0
    from .program import DEFAULT_BLEED, to_units

    b = to_units(DEFAULT_BLEED if bleed is True else bleed, prog.inch, "bleed")
    if b > max(prog.width, prog.height):
        raise ValueError(f"bleed {bleed!r} is larger than the {prog.width:g} x {prog.height:g} document")
    return int(math.ceil(b * d - 1e-6)) if b > 0 else 0


def _fresh_props(values: dict) -> dict:
    """An independent copy of the prop values for one run, so a program that changes
    a list or draws on an image prop cannot change later renders or the caller's
    objects."""
    return {k: _fresh(v) for k, v in values.items()}


def _fresh(v: Any) -> Any:
    if isinstance(v, Layer):
        return Layer.copy(v)
    if isinstance(v, list):
        return [_fresh(x) for x in v]
    if isinstance(v, dict):
        return {k: _fresh(x) for k, x in v.items()}
    if isinstance(v, set):
        return set(v)
    return v  # numbers, strings, colors and tuples cannot be changed in place


def _run(prog: Program, values: dict, d: float, pad: tuple[int, int, int, int] | None, facts: bool = True,
         bleed: float = 0.0):
    """Runs the program once on a fresh canvas: the whole document, or the pixel
    rectangle ``pad`` (a region, or with ``bleed`` the document grown by its bleed).
    Returns the canvas, the render state and the program time."""
    region = pad is not None and not bleed
    timed = bool(facts or region)
    state: dict[str, Any] = {"layers": {}, "time": {}, "depth": 0, "seed": values["seed"], "t": values["t"],
                             "inch": prog.inch, "reach": [], "region": region, "timed": timed,
                             "warnings": [], "bleed": float(bleed), "safe": prog.safe,
                             "text_runs": [] if facts else None}
    if pad is None:
        canvas = _new_surface(prog.width, prog.height, d, state, "canvas", timed=timed)
    else:
        fx0, fy0, fx1, fy1 = pad
        canvas = _new_surface((fx1 - fx0) / d, (fy1 - fy0) / d, d, state, "canvas", doc=prog.size,
                              origin=(fx0 / d, fy0 / d), document=(0.0, 0.0, float(prog.width), float(prog.height)),
                              timed=timed)
    accepts_any = prog._accepts_any
    param_names = prog._param_names
    call_args = {k: v for k, v in _fresh_props(values).items() if accepts_any or k in param_names}
    env = {"_seed": int(values["seed"]), "_inch": float(prog.inch), "_like": canvas,
           "_canvas": (0.0, 0.0, float(prog.width), float(prog.height))}
    if region:
        env["_track"] = state["reach"]
    t = values["t"]
    t = None if t is None else float(t)
    token = _ops.ENV.set(env)
    timer = _ops.TIMER.set(time_into) if timed else None
    time_token = _ops.TIME.set(t)
    warn_token = _ops.WARNINGS.set(state["warnings"])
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
        _ops.WARNINGS.reset(warn_token)
        _ops.TIME.reset(time_token)
        if timer is not None:
            _ops.TIMER.reset(timer)
        _ops.ENV.reset(token)
    return canvas, state, time.perf_counter() - t0


def render_frames(program: Program | str | os.PathLike, times, props: dict | None = None, *,
                  width: int | None = None, height: int | None = None, dpi: float | None = None,
                  density: float | None = None, long_edge: int | None = None, seed: int | None = None,
                  only: str | None = None, format: str = "rgba_premul", dither: bool = False):  # noqa: A002
    """Renders a sequence of frames for ``program`` at each time in ``times``,
    reusing the canvas and named-layer pixel buffers across frames.

    Returns a generator yielding one frame per time in ``times``, encoded according
    to ``format``:

    - ``"rgba_premul"`` (default): packed 8-bit premultiplied sRGB RGBA ``bytes``
      (``width * height * 4`` bytes).
    - ``"rgba"``: packed 8-bit straight-alpha sRGB RGBA ``bytes``.
    - ``"numpy_premul"``: float32 ``(h, w, 4)`` premultiplied sRGB NumPy array.
    - ``"numpy"``: float32 ``(h, w, 4)`` straight-alpha sRGB NumPy array.
    - ``"image"``: an ``Image`` (as from ``render(..., facts=False)``).

    ``dither=True`` enables blue-noise dithering for the 8-bit byte formats.
    ``only="name"`` outputs a single named layer on transparency.
    """
    if format not in _FRAME_FORMATS:
        raise ValueError(f"format must be one of {', '.join(repr(f) for f in _FRAME_FORMATS)}, got {format!r}")
    prog = load_program(program)
    d = _resolve_density(prog, width, height, dpi, density, long_edge)
    if not (d > 0 and math.isfinite(d)):
        raise ValueError(f"density must be a positive finite number, got {d}")
    base_values = prog.resolve(props, seed=seed)
    full_w, full_h = _px(prog.width * d), _px(prog.height * d)
    grid = (0.0, 0.0, full_w, full_h, d)
    doc_rect = (0.0, 0.0, float(prog.width), float(prog.height))
    print_dpi = d * prog.inch if (dpi is not None or prog.physical) else None
    accepts_any = prog._accepts_any
    param_names = prog._param_names
    passes_t = accepts_any or "t" in param_names
    base_call_args = {k: v for k, v in base_values.items() if accepts_any or k in param_names}
    has_mutable = any(isinstance(v, (Layer, list, dict, set)) for v in base_call_args.values())
    seed_val = int(base_values["seed"])
    base_warnings = [f"prop '{n}' is never used by the program" for n in _unused_props(prog)]

    def _gen():
        canvas: _BaseSurface | None = None
        layer_pool: dict[str, _BaseSurface] = {}
        for raw_t in times:
            t_start = time.perf_counter() if format == "image" else 0.0
            t_val = float(raw_t)
            state: dict[str, Any] = {
                "layers": {},
                "time": {},
                "depth": 0,
                "seed": seed_val,
                "t": t_val,
                "inch": prog.inch,
                "reach": [],
                "region": False,
                "timed": False,
                "warnings": [],
                "bleed": 0.0,
                "safe": prog.safe,
                "text_runs": None,
                "layer_pool": layer_pool,
            }
            if canvas is None:
                canvas = _new_surface(prog.width, prog.height, d, state, "canvas", timed=False)
            else:
                _reset_surface(canvas, prog.width, prog.height, d, state, "canvas")
            call_args = _fresh_props(base_call_args) if has_mutable else base_call_args
            if passes_t:
                if not has_mutable:
                    call_args = dict(base_call_args)
                call_args["t"] = t_val
            env = {"_seed": seed_val, "_inch": float(prog.inch), "_like": canvas, "_canvas": doc_rect}
            token = _ops.ENV.set(env)
            time_token = _ops.TIME.set(t_val)
            warn_token = _ops.WARNINGS.set(state["warnings"])
            t0 = time.perf_counter() if format == "image" else 0.0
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
                _ops.WARNINGS.reset(warn_token)
                _ops.TIME.reset(time_token)
                _ops.ENV.reset(token)
            t_program = (time.perf_counter() - t0) if format == "image" else 0.0

            named = state["layers"]
            if only is not None and only not in named:
                import difflib

                close = difflib.get_close_matches(only, list(named), n=1)
                hint = f" Did you mean '{close[0]}'?" if close else ""
                raise ValueError(f"no layer named '{only}'.{hint} Layers: {', '.join(named) or 'none'}")

            t0 = time.perf_counter() if format == "image" else 0.0
            if format == "image":
                if only is not None:
                    layers_out = {name: _native.take_layer(_on_grid(g, *grid)) for name, (g, _, _) in named.items()}
                    out_layer = _native.share_layer(layers_out[only])
                else:
                    out_layer = _native.take_layer(_on_grid(canvas, *grid))
                    for g, blend, opacity in named.values():
                        ex = g.extent
                        _native.composite(out_layer, g, blend, opacity, round(ex[0] * d), round(ex[1] * d))
                    layers_out = {name: _native.take_layer(_on_grid(g, *grid)) for name, (g, _, _) in named.items()}
                t_composite = time.perf_counter() - t0
                timings = {
                    "program_ms": round(t_program * 1000, 2),
                    "layers_ms": {},
                    "composite_ms": round(t_composite * 1000, 2),
                    "facts_ms": 0.0,
                    "total_ms": round((time.perf_counter() - t_start) * 1000, 2),
                }
                vals = dict(base_values)
                vals["t"] = t_val
                frame: Any = Image(out_layer, layers_out, {}, timings, base_warnings + state["warnings"],
                                   prog, vals, prog.size, dpi=print_dpi)
            else:
                if only is not None:
                    target = _on_grid(named[only][0], *grid)
                else:
                    target = _on_grid(canvas, *grid)
                    for g, blend, opacity in named.values():
                        ex = g.extent
                        _native.composite(target, g, blend, opacity, round(ex[0] * d), round(ex[1] * d))
                if format == "rgba_premul":
                    if target is canvas or (only is not None and target is named[only][0]):
                        frame = target._rgba_bytes_and_clear(premultiplied=True, dither=dither)
                    else:
                        frame = target.rgba_bytes(premultiplied=True, dither=dither)
                elif format == "rgba":
                    if target is canvas or (only is not None and target is named[only][0]):
                        frame = target._rgba_bytes_and_clear(premultiplied=False, dither=dither)
                    else:
                        frame = target.rgba_bytes(premultiplied=False, dither=dither)
                elif format == "numpy_premul":
                    frame = target.numpy(premultiplied=True)
                else:
                    frame = target.numpy(premultiplied=False)

            # Return named surfaces to the pool for reuse on the next frame.
            for name, (g, _, _) in named.items():
                layer_pool[name] = g
            yield frame

    return _gen()
