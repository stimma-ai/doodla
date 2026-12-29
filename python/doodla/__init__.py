"""doodla: a drawing library for agents.

Every op registered in the Rust core appears here automatically: filters and
materials as methods on ``Layer`` (and ``Canvas``), fields and constructors as
module functions, and engine objects as classes. ``doodla.help(name)`` shows an
op's documentation.
"""

from . import _native
from ._native import Field, Layer, load_image
from ._ops import help, install as _install, ops
from . import canvas as _canvas
from .canvas import *  # noqa: F403 - the p5 constants, Path and Gradient
from .look import compare, look
from .program import Color, Program, load_program, program, prop, props
from .render import Image, ProgramError, render, render_frames

__version__ = _native.__version__

__all__ = ["Canvas", "Field", "Layer", "help", "load_image", "ops"]
__all__ += ["Color", "Image", "Program", "ProgramError", "compare", "load_program", "look", "program", "prop",
            "props", "render", "render_frames"]
__all__ += [n for n in _canvas.__all__ if n != "Canvas"]
__all__ += _install(globals())

from .families import fields as _fields  # noqa: E402

__all__ += _fields._install(globals())
from .families import text as _text  # noqa: E402

_text._install(globals())
from .families import filters as _filters  # noqa: E402

_filters._install(globals())
from .families import glow as _glow  # noqa: E402

_glow._install(globals())
from .families import strokes as _strokes  # noqa: E402

_strokes._install(globals())
__import__("doodla.families.smoke", fromlist=["_install"])._install(globals())  # noqa: E402
__all__ += __import__("doodla.families.growth", fromlist=["_install"])._install(globals())  # noqa: E402
__import__("doodla.families.print", fromlist=["_install"])._install(globals())  # noqa: E402
__import__("doodla.families.paper", fromlist=["_install"])._install(globals())  # noqa: E402
__import__("doodla.families.relief", fromlist=["_install"])._install(globals())  # noqa: E402
__all__ += __import__("doodla.families.bubbles", fromlist=["_install"])._install(globals())  # noqa: E402
_canvas._after_install()
from .families import marble as _marble  # noqa: E402,F401 - adds Bath.preview and repr on import
