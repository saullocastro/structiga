"""structiga: isogeometric shell analysis with exact shape gradients for structural design.

The control points of a NURBS surface are the unknowns. A model is made of a :class:`Patch` (geometry), a
:class:`Section` (stiffness and mass) and a :class:`Shell` (supports, loads, analyses, results). A
:class:`Structure` joins several shells.
"""
from . import _core, cad, contact, fields, gradients, joints, measures, transfer, varying
from .gradients import RepeatedEigenvalueError
from .fields import CylinderChart, FunctionField, PlaneChart, SplineField, steered_thickness
from .patch import Patch
from .hierarchy import LocalPatch
from .joints import Curve, Joint
from .section import Laminate, Ply, Section, Value, isotropic
from .shell import Shell
from .structure import Structure
from . import dynamics, flutter, postbuckling, quasistatic, refinement, sliding, strength, vibration


def threads(n=None):
    """Number of threads for the assembly of vectors, matrices and gradients.

    Parameters
    ----------
    n : int, optional
        New number for the whole process. By default it is not changed.

    Returns
    -------
    int
        The number in use, 1 at the start.

    Raises
    ------
    ValueError
        If `n` is not positive.

    Notes
    -----
    The mesh is divided into strips that do not depend on the number of threads, and neighbours are never computed at the same time. All sums are therefore
    made in the same order, and the results are equal to the last bit for any number of threads.
    """
    if n is not None and not int(n) >= 1:
        raise ValueError(f"{n} threads: at least 1 is needed")
    return _core.threads(0 if n is None else int(n))


__version__ = "0.1.0.dev0"
__all__ = ["Curve", "CylinderChart", "FunctionField", "Joint", "Laminate", "LocalPatch", "Patch", "PlaneChart", "Ply", "Section", "Shell", "SplineField", "Structure", "RepeatedEigenvalueError", "Value", "cad", "contact", "dynamics", "fields", "flutter", "gradients", "isotropic", "joints", "measures", "postbuckling", "quasistatic", "refinement", "sliding", "steered_thickness", "strength", "threads", "transfer", "varying", "vibration"]
