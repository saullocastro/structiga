"""structiga: isogeometric shell analysis with exact shape gradients for structural design.

The control points of a NURBS surface are the unknowns. A model is made of a :class:`Patch` (geometry), a
:class:`Section` (stiffness and mass) and a :class:`Shell` (supports, loads, analyses, results).
"""
from . import gradients
from .gradients import RepeatedEigenvalueError
from .patch import Patch
from .section import Section, isotropic
from .shell import Shell

__version__ = "0.1.0.dev0"
__all__ = ["Patch", "Section", "Shell", "RepeatedEigenvalueError", "gradients", "isotropic"]
