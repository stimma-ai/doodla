"""doodla: a drawing library for agents.

Every op registered in the Rust core appears here automatically: filters and
materials as methods on ``Layer`` (and ``Canvas``), fields and constructors as
module functions, and engine objects as classes. ``doodla.help(name)`` shows an
op's documentation.
"""

from . import _native
from ._native import Field, Layer, load_image
from ._ops import help, install as _install, ops
from .canvas import Canvas

__version__ = _native.__version__

__all__ = ["Canvas", "Field", "Layer", "help", "load_image", "ops"]
__all__ += _install(globals())

from .families import fields as _fields  # noqa: E402

_fields._install(globals())
