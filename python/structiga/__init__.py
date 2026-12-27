"""structiga: isogeometric shell analysis with exact shape gradients for structural design.

The control points of a NURBS surface are the unknowns. A model is made of a :class:`Patch` (geometry), a
:class:`Section` (stiffness and mass) and a :class:`Shell` (supports, loads, analyses, results). A
:class:`Structure` joins several shells.
"""
import os

try:
    from . import _core
except ImportError as _e:
    if "_core." in (_e.path or ""):             # it exists, but does not load: the reason of the system
        raise
    raise ImportError("the kernel structiga._core is not built in this folder: install structiga with 'python -m pip install .', or build it in place with jobs/dev_build.sh") from None
from . import cad, contact, fields, gradients, joints, measures, transfer, varying
from .gradients import RepeatedEigenvalueError
from .fields import CylinderChart, FunctionField, PlaneChart, SplineField, steered_thickness
from .patch import Patch
from .hierarchy import LocalPatch
from . import checks
from .checks import AccuracyWarning
from .joints import Curve, Joint
from .section import Laminate, Ply, Section, Value, isotropic
from .shell import Shell
from .structure import Structure
from . import dynamics, flutter, postbuckling, quasistatic, refinement, sliding, strength, vibration, view


def threads(n=None):
    """Number of threads for the assembly of vectors, matrices and gradients and for the solution of the equations.

    Parameters
    ----------
    n : int, optional
        New number for the whole process. By default it is not changed.

    Returns
    -------
    int
        The number in use. At the start it is that of the environment variable `STRUCTIGA_THREADS`, else of `OMP_NUM_THREADS`, else the number of processors, at most 4.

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


def _first_threads():
    for name in ("STRUCTIGA_THREADS", "OMP_NUM_THREADS"):
        first = os.environ.get(name, "").split(",")[0].strip()      # OMP_NUM_THREADS may have a number for each nested level
        if first.isdigit() and int(first) > 0:
            return int(first)
    return min(4, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)


_core.threads(_first_threads())


__version__ = "0.1.0.dev0"
__all__ = ["AccuracyWarning", "Curve", "CylinderChart", "FunctionField", "Joint", "Laminate", "LocalPatch", "Patch", "PlaneChart", "Ply", "Section", "Shell", "SplineField", "Structure", "RepeatedEigenvalueError", "Value", "cad", "checks", "contact", "dynamics", "fields", "flutter", "gradients", "isotropic", "joints", "measures", "postbuckling", "quasistatic", "refinement", "sliding", "steered_thickness", "strength", "threads", "transfer", "varying", "vibration", "view"]
