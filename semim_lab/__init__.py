"""semim-lab: exact finite-support analogue of semi-supervised
M-estimation with multi-source heterogeneous data (arXiv:2612.27777)."""
from .core import *  # noqa: F401,F403
from . import core as _core

__all__ = [name for name in dir(_core) if not name.startswith("_")]
__version__ = "0.1.0"
