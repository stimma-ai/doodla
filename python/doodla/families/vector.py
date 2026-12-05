"""The p5 vocabulary that is plain Python: constants, color values and math.

Constants are strings (or numbers for the math ones) exactly as p5 spells them, so
``p.rect_mode(CENTER)`` and ``p.rect_mode("center")`` are the same call. Every name
here is also an attribute of the canvas (``p.CENTER``, ``p.PI``).
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Constants

PI = math.pi
HALF_PI = math.pi / 2
QUARTER_PI = math.pi / 4
TWO_PI = math.tau
TAU = math.tau
DEG_TO_RAD = math.pi / 180
RAD_TO_DEG = 180 / math.pi

# Color modes.
RGB = "rgb"
HSB = "hsb"
HSL = "hsl"

# Angle modes.
RADIANS = "radians"
DEGREES = "degrees"

# rect_mode, ellipse_mode, image_mode.
CORNER = "corner"
CORNERS = "corners"
CENTER = "center"
RADIUS = "radius"

# Stroke caps (as in p5: SQUARE ends flat at the endpoint, PROJECT extends past it).
ROUND = "round"
SQUARE = "square"
PROJECT = "project"
# Stroke joins.
MITER = "miter"
BEVEL = "bevel"

# arc modes.
OPEN = "open"
CHORD = "chord"
PIE = "pie"

# begin_shape kinds and end_shape.
POINTS = "points"
LINES = "lines"
TRIANGLES = "triangles"
TRIANGLE_FAN = "triangle_fan"
TRIANGLE_STRIP = "triangle_strip"
QUADS = "quads"
QUAD_STRIP = "quad_strip"
CLOSE = "close"

# Blend modes.
BLEND = "blend"
ADD = "add"
DARKEST = "darkest"
LIGHTEST = "lightest"
DIFFERENCE = "difference"
EXCLUSION = "exclusion"
MULTIPLY = "multiply"
SCREEN = "screen"
REPLACE = "replace"
REMOVE = "remove"
OVERLAY = "overlay"
HARD_LIGHT = "hard_light"
SOFT_LIGHT = "soft_light"
DODGE = "dodge"
BURN = "burn"
HUE = "hue"
SATURATION = "saturation"
COLOR = "color"
LUMINOSITY = "luminosity"

# Fill rules.
NONZERO = "nonzero"
EVENODD = "evenodd"

# image fit.
CONTAIN = "contain"
COVER = "cover"

# p5 filter() kinds.
THRESHOLD = "threshold"
GRAY = "gray"
OPAQUE = "opaque"
INVERT = "invert"
POSTERIZE = "posterize"
BLUR = "blur"
ERODE = "erode"
DILATE = "dilate"

CONSTANTS = [
    "PI", "HALF_PI", "QUARTER_PI", "TWO_PI", "TAU", "DEG_TO_RAD", "RAD_TO_DEG", "RGB", "HSB", "HSL", "RADIANS",
    "DEGREES", "CORNER", "CORNERS", "CENTER", "RADIUS", "ROUND", "SQUARE", "PROJECT", "MITER", "BEVEL", "OPEN",
    "CHORD", "PIE", "POINTS", "LINES", "TRIANGLES", "TRIANGLE_FAN", "TRIANGLE_STRIP", "QUADS", "QUAD_STRIP",
    "CLOSE", "BLEND", "ADD", "DARKEST", "LIGHTEST", "DIFFERENCE", "EXCLUSION", "MULTIPLY", "SCREEN", "REPLACE",
    "REMOVE", "OVERLAY", "HARD_LIGHT", "SOFT_LIGHT", "DODGE", "BURN", "HUE", "SATURATION", "COLOR", "LUMINOSITY",
    "NONZERO", "EVENODD", "CONTAIN", "COVER", "THRESHOLD", "GRAY", "OPAQUE", "INVERT", "POSTERIZE", "BLUR",
    "ERODE", "DILATE",
]


# ---------------------------------------------------------------------------
# Color values


class Color(tuple):
    """A color made by ``p.color(...)``: straight-alpha sRGB ``(r, g, b, a)`` in
    0..255. It is a tuple, so it works anywhere a color is accepted, and it keeps its
    value whatever the color mode. Read channels with ``.r .g .b .a``, ``.hex``, or
    ``p.red(c)``, ``p.hue(c)``, ..."""

    __slots__ = ()

    def __new__(cls, r: float, g: float, b: float, a: float = 255.0):
        return super().__new__(cls, (float(r), float(g), float(b), float(a)))

    r = property(lambda self: self[0], doc="Red, 0..255.")
    g = property(lambda self: self[1], doc="Green, 0..255.")
    b = property(lambda self: self[2], doc="Blue, 0..255.")
    a = property(lambda self: self[3], doc="Alpha, 0..255.")

    @property
    def hex(self) -> str:
        """``#rrggbb`` (``#rrggbbaa`` when not opaque)."""
        v = [max(0, min(255, round(c))) for c in self]
        return "#" + "".join(f"{c:02x}" for c in (v if v[3] != 255 else v[:3]))

    def with_alpha(self, a: float) -> "Color":
        """The same color with alpha ``a`` (0..255)."""
        return Color(self[0], self[1], self[2], a)

    def __repr__(self) -> str:
        return f"Color({', '.join(f'{c:g}' for c in self)})"


def _hsb(c) -> tuple[float, float, float]:
    r, g, b = (v / 255 for v in c[:3])
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d == 0:
        h = 0.0
    elif mx == r:
        h = 60 * (((g - b) / d) % 6)
    elif mx == g:
        h = 60 * ((b - r) / d + 2)
    else:
        h = 60 * ((r - g) / d + 4)
    s = 0.0 if mx == 0 else d / mx
    return h, s, mx


def _hsl(c) -> tuple[float, float, float]:
    r, g, b = (v / 255 for v in c[:3])
    mx, mn = max(r, g, b), min(r, g, b)
    light = (mx + mn) / 2
    d = mx - mn
    s = 0.0 if d == 0 else d / (1 - abs(2 * light - 1))
    return _hsb(c)[0], s, light


def lerp_color(c1, c2, amt: float) -> Color:
    """The color ``amt`` (0..1) of the way from ``c1`` to ``c2``, mixed in sRGB as p5
    does. Both must be ``Color`` values or ``(r, g, b[, a])`` tuples in 0..255."""
    a = tuple(c1) + (255.0,) * (4 - len(c1))
    b = tuple(c2) + (255.0,) * (4 - len(c2))
    t = min(1.0, max(0.0, amt))
    return Color(*(x + (y - x) * t for x, y in zip(a, b)))


# ---------------------------------------------------------------------------
# Math (p5 names)


def map_range(value: float, start1: float, stop1: float, start2: float, stop2: float,
              within_bounds: bool = False) -> float:
    """Re-maps ``value`` from ``start1..stop1`` to ``start2..stop2`` (p5 ``map``)."""
    out = start2 + (stop2 - start2) * ((value - start1) / (stop1 - start1))
    if within_bounds:
        lo, hi = min(start2, stop2), max(start2, stop2)
        out = min(hi, max(lo, out))
    return out


def constrain(n: float, low: float, high: float) -> float:
    """``n`` limited to ``low..high``."""
    return min(high, max(low, n))


def lerp(start: float, stop: float, amt: float) -> float:
    """The number ``amt`` of the way from ``start`` to ``stop``."""
    return start + (stop - start) * amt


def norm(value: float, start: float, stop: float) -> float:
    """Where ``value`` sits between ``start`` and ``stop``, as 0..1."""
    return (value - start) / (stop - start)


def dist(*args: float) -> float:
    """Distance between ``(x1, y1)`` and ``(x2, y2)`` (or two 3D points)."""
    if len(args) == 4:
        return math.hypot(args[2] - args[0], args[3] - args[1])
    if len(args) == 6:
        return math.dist(args[:3], args[3:])
    raise TypeError(f"dist() takes 4 or 6 numbers, got {len(args)}")


def mag(*args: float) -> float:
    """Length of the vector ``(x, y)`` or ``(x, y, z)``."""
    return math.hypot(*args)


def sq(n: float) -> float:
    """``n * n``."""
    return n * n


def fract(n: float) -> float:
    """The fractional part of ``n``."""
    return n - math.floor(n)


def degrees(r: float) -> float:
    """Radians to degrees."""
    return math.degrees(r)


def radians(d: float) -> float:
    """Degrees to radians."""
    return math.radians(d)


MATH = {
    "map": map_range, "constrain": constrain, "lerp": lerp, "norm": norm, "dist": dist, "mag": mag, "sq": sq,
    "sqrt": math.sqrt, "pow": pow, "exp": math.exp, "log": math.log, "abs": abs, "floor": math.floor,
    "ceil": math.ceil, "round": round, "min": min, "max": max, "fract": fract, "sin": math.sin, "cos": math.cos,
    "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "degrees": degrees, "radians": radians, "lerp_color": lerp_color,
}

__all__ = CONSTANTS + ["lerp_color"]
