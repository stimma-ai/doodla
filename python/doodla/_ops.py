"""Generates the Python surface from the op registry.

Each op spec becomes a real function with a signature and a docstring. Filters and
materials become ``Layer`` methods that change the layer in place and return it;
fields and constructors become module functions; methods (``"brush.stroke"``) become
methods of a generated class per object type. Every name is available in both
``snake_case`` and ``camelCase``.
"""

from __future__ import annotations

import contextvars
import inspect
import numbers
from typing import Any

from . import _native, _transform

_P = inspect.Parameter
_SPECS: dict[str, dict] = {}
_ALIASES: dict[str, str] = {}
_CLASSES: dict[str, type] = {}

#: Surroundings a program render sets for every op call (``_seed``, ``_inch``,
#: ``_canvas``, and ``_like``, the canvas fields fill by default). Empty outside a render.
ENV: contextvars.ContextVar[dict] = contextvars.ContextVar("doodla_env", default={})

#: Inside a program render, ``timer(surface, call)`` runs ``call`` and adds its time to
#: the named layer it draws into. None outside a render.
TIMER: contextvars.ContextVar = contextvars.ContextVar("doodla_timer", default=None)

#: Inside a program render, the program's time ``t`` in seconds. Ops with a ``t``
#: parameter take it when the call does not pass ``t=``. None outside a render.
TIME: contextvars.ContextVar = contextvars.ContextVar("doodla_time", default=None)

#: Inside a program render, the list its warnings are collected in. None outside a render.
WARNINGS: contextvars.ContextVar = contextvars.ContextVar("doodla_warnings", default=None)


def warn(message: str) -> None:
    """Adds a warning to the render in progress (once); does nothing outside a render."""
    out = WARNINGS.get()
    if out is not None and message not in out:
        out.append(message)


def _surface_in(kwargs: dict) -> Any:
    """The first argument that is a program's drawing surface, if any."""
    for v in kwargs.values():
        if isinstance(v, _native.Layer) and "_state" in getattr(v, "__dict__", ()):
            return v
    return None


def _region_data(values: Any, doc: Any) -> bool:
    """Whether any of ``values`` (searched through lists and tuples) is part of a region
    render's document: one of its region-sized surfaces, or a Field on some grid other
    than the whole document (one computed from such a surface)."""
    for v in values:
        if isinstance(v, (list, tuple)):
            if _region_data(v, doc):
                return True
        elif isinstance(v, _native.Field):
            if doc is not None and tuple(v.extent) != tuple(doc):
                return True
        elif getattr(v, "_document", None) is not None:
            return True
    return False


def _untrack(kwargs: dict, touches: bool) -> None:
    """In a region render, an op's reach only matters for the region when the op reads
    or writes the region's surfaces. A layer built apart from the document (a photo
    made into a sticker, an image a palette is taken from) is computed whole, and it
    reaches the region only through the verb that draws it in, which counts its own
    reach."""
    if not touches:
        kwargs.pop("_track", None)


#: Keywords every filter and material accepts, handled once by the dispatcher.
_MIX_PARAMS = [
    {"name": "mask", "kind": "field", "default": None, "required": False, "range": None, "sweep": None,
     "choices": None, "varying": False,
     "doc": "Where the op applies: a Field (0..1) or a Layer's alpha. Elsewhere the layer is unchanged."},
    {"name": "amount", "kind": "scalar", "default": 1.0, "required": False, "range": (0.0, 1.0), "sweep": None,
     "choices": None, "varying": True, "doc": "Mix with the original, 0..1, a number or a Field."},
]

#: Keywords field ops accept to say which canvas grid to fill, and the reserved
#: argument each sets. The same three words (``like=``, ``extent=``, ``density=``) set
#: the grid or area of every op that builds something without a layer to draw on.
_GRID_PARAMS = [
    ("like", "_like", "A Layer (or canvas) whose extent and density the field takes. Inside a program the "
                      "canvas is used by default."),
    ("extent", "_size", "(width, height) or (x, y, width, height) of the grid in document units, when there "
                        "is no layer to copy."),
    ("density", "_density", "Pixels per document unit of the grid, with extent=."),
]

#: Grid keywords of 0.1 and what replaced them.
_OLD_GRID = {"grid_size": "extent", "grid_density": "density", "size": "extent"}


def renamed_error(fn: str, old: str, new: str) -> TypeError:
    """The error for a keyword that doodla 0.2 renamed: it names the new spelling."""
    if all(c.islower() or c.isdigit() or c in "_=" for c in new):
        return TypeError(f"{fn}() has no argument '{old}': it is called '{new}' now.")
    return TypeError(f"{fn}() has no argument '{old}': {new}")


def camel(name: str) -> str:
    """``snake_case`` to ``camelCase``."""
    head, *rest = name.split("_")
    return head + "".join(p[:1].upper() + p[1:] for p in rest)


def snake(name: str) -> str:
    """``camelCase`` to ``snake_case``."""
    out = []
    for i, c in enumerate(name):
        if c.isupper() and i and (name[i - 1].islower() or name[i - 1].isdigit()):
            out.append("_")
        out.append(c.lower())
    return "".join(out)


def _describe(p: dict) -> str:
    kind = p["kind"]
    if p["choices"]:
        kind = " | ".join(repr(c) for c in p["choices"])
    elif p["varying"] and kind != "scalar":
        kind += " or Field"
    bits = [kind]
    if p["required"]:
        bits.append("required")
    elif p["name"] == "t" and p["default"] is None and p["kind"] == "float":
        bits.append("default: the program's time")
    elif p["default"] is not None:
        bits.append(f"default {p['default']!r}")
    if p["range"]:
        bits.append(f"range {p['range'][0]:g}..{p['range'][1]:g}")
    return f"{p['name']} ({', '.join(bits)}): {p['doc']}".rstrip(": ")


def _docstring(spec: dict, extra: list[dict] | None = None) -> str:
    lines = [spec["doc"], ""]
    params = list(spec["params"]) + list(extra or [])
    if params:
        lines.append("Parameters:")
        lines += [f"    {_describe(p)}" for p in params]
    return "\n".join(lines)


def _sig_params(spec: dict) -> list[inspect.Parameter]:
    out = []
    for p in spec["params"]:
        default = _P.empty if p["required"] else p["default"]
        out.append(_P(p["name"], _P.POSITIONAL_OR_KEYWORD, default=default))
    return out


def _bind_into(name: str, names: tuple[str, ...], args: tuple, kwargs: dict) -> None:
    if kwargs:
        for k, v in kwargs.items():
            if isinstance(v, Object):
                kwargs[k] = v._handle
    if args:
        n = len(args)
        if n > len(names):
            raise TypeError(f"{name}() takes at most {len(names)} positional arguments ({n} given)")
        if kwargs:
            pos = names[:n]
            for k in kwargs:
                if k in pos or (not k.islower() and snake(k) in pos):
                    raise TypeError(f"{name}() got multiple values for argument '{k}'")
        for k, v in zip(names, args):
            kwargs[k] = v._handle if isinstance(v, Object) else v
    elif len(kwargs) > 1:
        # Two spellings of one parameter (``radius=`` and ``Radius=``).
        seen: dict[str, str] = {}
        for k in kwargs:
            key = snake(k)
            if key in seen:
                raise TypeError(f"{name}() got multiple values for argument '{key}' ('{seen[key]}' and '{k}')")
            seen[key] = k


def _check_color_mode(name: str, surface: Any, colors: tuple, kwargs: dict) -> None:
    """Warns when a canvas whose color_mode() is not the default 0..255 RGB passes an
    op a color as plain numbers: op colors are always 0..255 RGB(A) levels."""
    mode = getattr(surface, "_color_mode", None)
    if mode is None or WARNINGS.get() is None:
        return
    from .families.vector import Color

    for k in colors:
        v = kwargs.get(k)
        numeric = (isinstance(v, numbers.Real) and not isinstance(v, bool)) or (
            isinstance(v, (list, tuple)) and not isinstance(v, Color) and v
            and all(isinstance(c, numbers.Real) for c in v))
        if numeric:
            m = mode()
            if tuple(m) != ("rgb", 255.0, 255.0, 255.0, 255.0):
                warn(f"{name}(): {k}={v!r} is read as 0..255 levels; color_mode() applies only to p5 "
                     f"drawing calls, so pass p.color(...) or a hex string to use the current mode")
            return


def _wrap(value: Any) -> Any:
    if isinstance(value, _native.Object):
        cls = _CLASSES.get(value.type_name)
        return cls(value) if cls else value
    return value


def _layer_method(spec: dict):
    name = spec["name"]
    names = tuple(p["name"] for p in spec["params"])
    call_op = _native.call_op
    env_get = ENV.get
    roles = _transform.roles(spec)
    matrix_of = _transform.matrix_of
    timed = "t" in names
    time_get = TIME.get
    colors = tuple(p["name"] for p in spec["params"] if p["kind"] == "color")

    def method(self, *args, **kwargs):
        _bind_into(name, names, args, kwargs)
        if timed and kwargs.get("t") is None:
            t = time_get()
            if t is not None:
                kwargs["t"] = t
        if colors:
            _check_color_mode(name, self, colors, kwargs)
        e = env_get()
        if roles is not None:
            # Drawn through the canvas transform, as every p5 verb is.
            m = matrix_of(self)
            if m is not None:
                _transform.apply(roles, kwargs, m, float(e.get("_inch", 96.0)) if e else 96.0, self.density,
                                 self)
        if e:
            if "_track" in e:
                touches = _region_data((self,), e.get("_canvas")) or _region_data(kwargs.values(), e.get("_canvas"))
            for k, v in e.items():
                if k != "_like" and k not in kwargs:
                    kwargs[k] = v
            if "_track" in e:
                _untrack(kwargs, touches)
        result = call_op(name, self, **kwargs)
        return self if result is None else _wrap(result)

    params = [_P("self", _P.POSITIONAL_OR_KEYWORD)] + _sig_params(spec)
    params += [_P(p["name"], _P.KEYWORD_ONLY, default=p["default"]) for p in _MIX_PARAMS]
    method.__signature__ = inspect.Signature(params)
    method.__doc__ = _docstring(spec, _MIX_PARAMS)
    return method


def _function(spec: dict):
    name = spec["name"]
    names = tuple(p["name"] for p in spec["params"])
    grid = spec["kind"] == "field"
    own = set(names)
    grid_params = [g for g in _GRID_PARAMS if g[0] not in own] if grid else []
    grid_keys = tuple((g, ug) for g, ug, _ in grid_params)
    # An op-specific rename (text_field size= is font_size=) explains itself in the core.
    own_renames = {old for ops, old, _ in _native.renamed() if name in ops}
    old_grid = {k: v for k, v in _OLD_GRID.items() if k not in own and k not in own_renames} if grid else {}
    call_op = _native.call_op
    env_get = ENV.get
    timer_get = TIMER.get
    timed = "t" in own
    time_get = TIME.get

    def function(*args, **kwargs):
        explicit_size = False
        if old_grid:
            for k in kwargs:
                if k in old_grid:
                    raise renamed_error(name, k, old_grid[k])
        if grid_keys:
            for g, ug in grid_keys:
                if g in kwargs:
                    v = kwargs.pop(g)
                    if g == "density" and isinstance(v, _native.Field):
                        raise TypeError(f"{name}(): density= is the grid's pixels per document unit; a Field of "
                                        f"densities goes in density_field=" if "density_field" in own else
                                        f"{name}(): density= is the grid's pixels per document unit, not a Field")
                    if v is not None:
                        kwargs[ug] = v
                        if ug == "_size":
                            explicit_size = True
        _bind_into(name, names, args, kwargs)
        if timed and kwargs.get("t") is None:
            t = time_get()
            if t is not None:
                kwargs["t"] = t
        e = env_get()
        if e:
            if "_track" in e:
                doc = e.get("_canvas")
                touches = _region_data(kwargs.values(), doc)
                if grid and not explicit_size and "_like" not in kwargs:
                    # A field filled on the canvas's grid covers the region only.
                    touches = touches or _region_data((e.get("_like"),), doc)
            for k, v in e.items():
                if k not in kwargs and not (explicit_size and k == "_canvas"):
                    kwargs[k] = v
            if "_track" in e:
                _untrack(kwargs, touches)
        timer = timer_get()
        if timer is not None:
            into = _surface_in(kwargs)
            if into is not None:
                return _wrap(timer(into, lambda: call_op(name, None, **kwargs)))
        return _wrap(call_op(name, None, **kwargs))

    params = _sig_params(spec) + [_P(g, _P.KEYWORD_ONLY, default=None) for g, _, _ in grid_params]
    function.__signature__ = inspect.Signature(params)
    extra = [{"name": g, "kind": "keyword", "default": None, "required": False, "range": None,
              "choices": None, "varying": False, "doc": d} for g, _, d in grid_params]
    function.__doc__ = _docstring(spec, extra)
    return function


class Object:
    """Base of generated engine-object classes; wraps a native handle."""

    __slots__ = ("_handle",)

    def __init__(self, handle):
        self._handle = handle

    def __repr__(self) -> str:
        return f"<doodla {type(self).__name__}>"


def _object_method(spec: dict):
    name = spec["name"]
    names = tuple(p["name"] for p in spec["params"])
    call_op = _native.call_op
    env_get = ENV.get
    timer_get = TIMER.get
    timed = "t" in names
    time_get = TIME.get

    def method(self, *args, **kwargs):
        _bind_into(name, names, args, kwargs)
        if timed and kwargs.get("t") is None:
            t = time_get()
            if t is not None:
                kwargs["t"] = t
        e = env_get()
        if e:
            for k, v in e.items():
                if k != "_like" and k not in kwargs:
                    kwargs[k] = v
        timer = timer_get()
        if timer is not None:
            into = _surface_in(kwargs)
            if into is not None:
                out = timer(into, lambda: call_op(name, self._handle, **kwargs))
                return self if out is None else _wrap(out)
        out = call_op(name, self._handle, **kwargs)
        # A method that changes its object returns the object, so calls chain.
        return self if out is None else _wrap(out)

    method.__signature__ = inspect.Signature([_P("self", _P.POSITIONAL_OR_KEYWORD)] + _sig_params(spec))
    method.__doc__ = _docstring(spec)
    return method


def _named(fn, name: str, qual: str):
    fn.__name__ = name
    fn.__qualname__ = qual
    return fn


def install(namespace: dict) -> list[str]:
    """Adds every op to ``Layer``, to ``namespace`` (the ``doodla`` module) and to
    generated object classes. Returns the public names added to the namespace."""
    exported: list[str] = []
    owners: dict[tuple[str, str], dict] = {}

    def claim(where: str, n: str, spec: dict) -> None:
        """Fails when two ops would get the same Python name, naming both families."""
        other = owners.get((where, n))
        if other is not None and other is not spec:
            raise RuntimeError(
                f"ops '{other['name']}' (family '{other['family']}') and '{spec['name']}' (family "
                f"'{spec['family']}') would both be {where}.{n}; op names must be unique")
        owners[(where, n)] = spec

    for spec in _native.ops():
        name = spec["name"]
        _SPECS[name] = spec
        _ALIASES[camel(name.replace(".", "_"))] = name
        kind = spec["kind"]
        if kind in ("filter", "material"):
            for n in {name, camel(name)}:
                claim("Layer", n, spec)
                if n in _native.Layer.__dict__ and not hasattr(getattr(_native.Layer, n), "__wrapped_op__"):
                    raise RuntimeError(f"op '{name}' (family '{spec['family']}') would replace Layer.{n}")
                fn = _named(_layer_method(spec), n, f"Layer.{n}")
                fn.__wrapped_op__ = name
                setattr(_native.Layer, n, fn)
        elif kind == "method":
            obj, _, meth = name.partition(".")
            cls_name = "".join(p.title() for p in obj.split("_"))
            cls = _CLASSES.get(obj)
            if cls is None:
                cls = type(cls_name, (Object,), {"__slots__": (), "__module__": "doodla"})
                _CLASSES[obj] = cls
                namespace[cls_name] = cls
                exported.append(cls_name)
            for n in {meth, camel(meth)}:
                claim(cls_name, n, spec)
                setattr(cls, n, _named(_object_method(spec), n, f"{cls_name}.{n}"))
        else:
            for n in {name, camel(name)}:
                claim("doodla", n, spec)
                if n in namespace:
                    raise RuntimeError(f"op '{name}' would shadow doodla.{n}")
                namespace[n] = _named(_function(spec), n, n)
                exported.append(n)
    return sorted(exported)


def ops() -> list[dict]:
    """Every op spec as plain data."""
    return list(_SPECS.values())


def help(name: Any = None) -> None:  # noqa: A001 - mirrors the builtin on purpose
    """Prints an op's documentation and parameters. Accepts the op name in
    ``snake_case`` or ``camelCase``, or a generated function or method. Without an
    argument, lists every op by family."""
    if name is None:
        families: dict[str, list[str]] = {}
        for s in _SPECS.values():
            families.setdefault(s["family"], []).append(s["name"])
        for fam in sorted(families):
            print(f"{fam}: {', '.join(sorted(families[fam]))}")
        return
    if callable(name):
        name = name.__name__
    key = name if name in _SPECS else _ALIASES.get(name, snake(name))
    spec = _SPECS.get(key)
    if spec is None:
        import difflib

        close = difflib.get_close_matches(key, list(_SPECS), n=1)
        hint = f" Did you mean '{close[0]}'?" if close else ""
        raise ValueError(f"there is no op named '{name}'.{hint}")
    extra = _MIX_PARAMS if spec["kind"] in ("filter", "material") else None
    print(f"{spec['name']}  [{spec['family']} {spec['kind']}]")
    print(_docstring(spec, extra))
