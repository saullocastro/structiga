r"""Models with locally refined meshes, estimates of the error of a result, and refinement until a tolerance is reached.

The basis is that of :class:`structiga.LocalPatch`. ``model.refined(...)`` divides elements near named places; :func:`estimate` tells how far a result is from that of a model with halved elements and which elements
are to blame; :func:`adapt` repeats both.
"""
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import _core
from .checks import quiet
from .hierarchy import LocalPatch
from .model import unrecorded
from .patch import _axis, _place

__all__ = ["Adapted", "BucklingLoad", "Compliance", "Displacement", "Estimate", "Frequency", "StrengthBound", "adapt", "estimate", "transfer"]


# ---- the same model on another mesh ----
def _fits(patch, uv, elements, single, what):
    """Points of a joint, a support or a load given by the user must still integrate over the finer elements."""
    if elements is not None:
        raise ValueError(f"{what} is given with the elements of its points, which a finer mesh does not have: add it to the refined model")
    if single or len(uv) < 2:
        return
    e = patch.element_at(uv)
    between = uv[:-1, None] + (uv[1:] - uv[:-1])[:, None] * (np.arange(1, 16) / 16)[:, None]
    few = np.setdiff1d(np.r_[e, patch.element_at(between.reshape(-1, 2))], np.flatnonzero(np.bincount(e) >= 2))
    if len(few) > 2:                                            # the first and the last element may be cut by the ends
        raise ValueError(f"{what} has fewer than two points in {len(few)} elements of the refined mesh: add it to the refined model with more points, or use join()")


def _replay(new, log):
    patches = [s.patch for s in new.shells]
    for name, args, kwargs in log:
        if name in ("constrain", "add_load_vector") or (name in ("fix", "fix_shear") and hasattr(new, "patch") and not all(isinstance(w, str) for w in np.atleast_1d(np.asarray(args[0] if args else kwargs["where"], object)))):
            raise ValueError(f"{name} was called with numbers of unknowns or control points, which a finer mesh does not have: use edges, curves and points, or add it to the refined model")
        for a in (*args, *kwargs.values()):
            if type(a).__name__ == "Curve":
                _fits(patches[a.patch], a.uv, a.elements, a.single, repr(a))
            elif type(a).__name__ == "Joint":
                for p, uv in zip(a.patches, a.uv):
                    _fits(patches[p], uv, a.elements, False, repr(a))
        getattr(new, name)(*args, **kwargs)


def _late(entry):
    return entry[0] == "add_contact"                            # contacts belong to the imperfect geometry


def rebuilt(model, patches):
    """The model on other meshes of the same surfaces: all calls that defined it are repeated.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    patches : list of Patch
        One for every shell.

    Returns
    -------
    Shell or Structure
        New model.

    Raises
    ------
    ValueError
        If a call cannot be repeated.
    """
    from .cad import CadStructure
    from .imperfect import _moved
    from .shell import Shell
    from .structure import Structure
    shifts = [np.array(np.broadcast_to(p._shift, (p.n, 3))) for p in patches]
    bent = any(np.any(s) for s in shifts)
    perfect = []
    for p, s in zip(patches, shifts):                           # joints are looked for and supports are made on the perfect geometry, as at the first time
        q = p._with(p.P - s.reshape(p.P.shape), p.w, p.dP, p.dw, p.names) if bent else p
        q.T, q.base = p.T, p.base
        perfect.append(q)

    def shell(s, p):
        if s.trimmed:
            raise ValueError("a trimmed patch that is given by its quadrature points: a finer mesh needs its CAD face, see Structure.from_shape")
        new = Shell(p, s.section, s.quadrature, s.theory)
        _replay(new, [e for e in s._log if not _late(e)])
        return new
    with unrecorded():
        if isinstance(model, CadStructure):
            new = object.__new__(CadStructure)
            new.shape, new.faces, new.splines = model.shape, model.faces, model.splines
            new.coupling = model.coupling
            new._build(perfect, [s.section for s in model.shells], [s.theory for s in model.shells], model.penalty, model._hinges)
            for s, t in zip(new.shells, model.shells):
                _replay(s, t._log)
                s._log = list(t._log)
        elif model.shells[0] is model:
            new = shell(model, perfect[0])
        else:
            new = Structure([shell(s, p) for s, p in zip(model.shells, perfect)], model._auto, model.penalty, model.tol, coupling=model.coupling)
            for s, t in zip(new.shells, model.shells):
                s._log = list(t._log)
        if model.shells[0] is not model:
            _replay(new, [e for e in model._log if not _late(e)])
        if bent:
            new = _moved(new, np.concatenate(shifts), {})
        if hasattr(model, "_amplitudes"):
            new._amplitudes = model._amplitudes
        _replay(new, [e for e in model._log if _late(e)])
        new._log = list(model._log)
    return new


# ---- places ----
NAMED = "joints", "supports", "corners", "forces", "holes", "outline"


def _outlines(model, holes):
    r = []
    for s in model.shells:
        for c in getattr(getattr(s, "_spline", None), "outline", ()):
            if c.slit or (holes and not c.loop):
                continue
            uv = np.clip(c.point_at(np.linspace(0, 1, 201))[0], (s.patch.U[0], s.patch.V[0]), (s.patch.U[-1], s.patch.V[-1]))
            r.append(s.patch.evaluate(uv))
    return r


def _points(model, where):
    from .strength import _Zone
    X = []
    for w in where if isinstance(where, list) and not np.all([np.isscalar(x) and not isinstance(x, str) for x in where]) else [where]:
        if isinstance(w, str) and w in NAMED:
            if w in ("holes", "outline"):
                x = _outlines(model, w == "holes")
            else:
                z = object.__new__(_Zone)
                z.model, z.of = model, []
                getattr(z, "_" + w)()
                x = [model.shells[i].patch.evaluate(uv) for i, uv, _, _ in z.of]
            if not x:
                raise ValueError(f"the model has no {w} near which elements could be divided")
            X += x
            continue
        try:
            x = np.atleast_2d(np.array(w, float))
        except (TypeError, ValueError):
            x = None
        if x is not None and x.ndim == 2 and x.shape[1] == 3 and np.all(np.isfinite(x)):
            X.append(x)
        elif x is None and hasattr(model, "edges_at"):
            X += [np.array([e.point_at(float(f)) for f in np.linspace(0, 1, 201)], float) for e in model.edges_at(w)]
        else:
            raise ValueError(f"place {w!r}: use {', '.join(NAMED)}, points in space" + (", or tags, functions and edges of the CAD shape" if hasattr(model, "edges_at") else ""))
    return np.concatenate(X)


def _extent(patch):
    """Middle, radius and longest side of every element, from its corners."""
    B = patch.boxes
    X = np.stack([patch.evaluate(np.stack(c, 1)) for c in ((B[:, 0], B[:, 1]), (B[:, 2], B[:, 1]), (B[:, 2], B[:, 3]), (B[:, 0], B[:, 3]), ((B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2))])
    return X[4], np.linalg.norm(X[:4] - X[4], axis=2).max(0), np.linalg.norm(X[:4] - np.roll(X[:4], -1, 0), axis=2).max(0)


def _filled(shell):
    """Elements that contain material."""
    r = np.zeros(len(shell.patch.boxes), bool)
    r[np.unique(shell.patch.element_at(shell.points[0]))] = True
    return r


def _halved(x, times):
    for _ in range(times):
        x = np.sort(np.r_[x, (x[1:] + x[:-1]) / 2])
    return x


def _alike(shell, i, other):
    """The patch of a shell with the elements divided as in another one."""
    if not isinstance(other, LocalPatch):
        return shell.patch
    p = shell.patch if isinstance(shell.patch, LocalPatch) else LocalPatch(shell.patch, [])
    if any(len(np.unique(a)) != len(np.unique(b)) for a, b in zip(p.levels[0].knots, other.levels[0].knots)):
        raise ValueError(f"shell {i}: {p.levels[0].shape} and {other.levels[0].shape} functions on the coarse meshes, they must be equal")
    marks = other._marks()[1]
    for k, m in enumerate(p._marks()[1]):                       # what is divided already stays divided
        marks[k:k + 1] = [marks[k] | m if k < len(marks) else m]
    uv, void = shell.points[0], []                              # elements in the holes of the pattern, as far as they have no material here
    for l in np.unique(other.void[:, 0]):
        v = other.void[other.void[:, 0] == l]
        i, j = (np.clip(np.searchsorted(k, x, "right") - 1, 0, len(k) - 2) for k, x in zip([_halved(b, l) for b in p.levels[0].breaks], uv.T))
        void.append(v[~np.isin(v[:, 1] * 2**32 + v[:, 2], i * 2**32 + j)])
    return shell._divided([], p._remade(marks, np.concatenate(void) if void else None))


def refined(model, where, distance, size, levels, elements, like):
    if (where is None) + (elements is None) + (like is None) != 2:
        raise ValueError("give the places, the elements or a model with the same mesh, one of them")
    if like is not None:
        if len(like.shells) != len(model.shells):
            raise ValueError(f"a model with {len(like.shells)} shells is no pattern for one with {len(model.shells)}")
        return rebuilt(model, [_alike(s, i, t.patch) for i, (s, t) in enumerate(zip(model.shells, like.shells))])
    if elements is not None:
        if model.shells[0] is model and not isinstance(elements, dict):
            elements = {0: elements}
        if not isinstance(elements, dict) or set(elements) - set(range(len(model.shells))):
            raise ValueError(f"elements of a structure: a dict from the numbers of the shells, 0 to {len(model.shells) - 1}, is needed")
        return rebuilt(model, [s._divided(elements[i]) if i in elements and len(elements[i]) else s.patch for i, s in enumerate(model.shells)])
    if not distance >= 0 or (size is not None and not size > 0) or (size is None and not levels >= 1):
        raise ValueError(f"distance {distance}, size {size}, levels {levels}: the distance must not be negative, the others must be positive")
    tree, patches, divided = cKDTree(_points(model, where)), [], False
    level = lambda p: p.leaves[:, 0] if isinstance(p, LocalPatch) else np.zeros(len(p.boxes), int)
    for s in model.shells:
        p = first = s.patch
        ok, start = _filled(s), level(first)
        while True:
            c, r, L = _extent(p)
            at = first.element_at((p.boxes[:, :2] + p.boxes[:, 2:]) / 2)
            near = (tree.query(c)[0] - r <= distance * (1 + 1e-9)) & ok[at]
            e = near & (L > size * (1 + 1e-6) if size is not None else level(p) < start[at] + levels)
            if not e.any():
                break
            p, divided = s._divided(e, p), True
        patches.append(p)
    if not divided and size is None:
        raise ValueError(f"no element is closer than {distance:.3g} to {where!r}")
    return rebuilt(model, patches)


# ---- knots along one direction ----
def divided(model, parts, knots):
    """The model with further knot lines through whole patches: see ``divided`` of the models."""
    n = len(model.shells)

    def each(x, what):
        x = {} if x is None else x if isinstance(x, dict) else {i: x for i in range(n)}
        if set(x) - set(range(n)):
            raise ValueError(f"{what}: numbers of shells {sorted(set(x) - set(range(n)))} do not exist, the model has {n}")
        if any(len(v) != 2 for v in x.values()):
            raise ValueError(f"{what}: one entry for u and one for v is needed")
        return x
    parts, knots = each(parts, "parts"), each(knots, "knots")
    if not parts and not knots:
        raise ValueError("give the parts of the elements or the knots")
    patches = []
    for i, s in enumerate(model.shells):
        if i not in parts and i not in knots:
            patches.append(s.patch)
            continue
        if isinstance(s.patch, LocalPatch):
            raise ValueError(f"the shell {i} has elements that are divided in some places: divide whole rows of elements first, and refine near places afterwards")
        m, k = parts.get(i, (1, 1)), [np.asarray(x, float).ravel() for x in knots.get(i, ((), ()))]
        if any(x != int(x) or x < 1 for x in m):
            raise ValueError(f"parts {m} of the shell {i}: positive whole numbers are needed")
        for x, U, name in zip(k, (s.patch.U, s.patch.V), "uv"):
            if len(x) and np.abs(x[:, None] - np.r_[U, np.sort(x)[:-1][np.diff(np.sort(x)) == 0]]).min() < 1e-9 * np.ptp(U):
                raise ValueError(f"knots {x} along {name} of the shell {i}: they must differ from each other and from those that exist, or the shell would lose its smooth functions there")
        q = s.patch.refine(elements=tuple(int(x) for x in m), knots=k)
        q._shift = _inserted(s.patch, q, True) @ np.broadcast_to(s.patch._shift, (s.patch.n, 3)) if np.any(s.patch._shift) else 0.0
        patches.append(q)
    return rebuilt(model, patches)


def _inserted(a, b, rational=False):
    """Matrix from the homogeneous coefficients of a patch to those of the same one with more knots, exact by the polar form. rational: for values at the control points."""
    r = []
    for U, V, p, q in ((a.U, b.U, a.p, b.p), (a.V, b.V, a.q, b.q)):
        x, m = np.unique(U, return_counts=True)
        y, n = np.unique(V, return_counts=True)
        at = np.minimum(np.searchsorted(y, x), len(y) - 1)
        if isinstance(a, LocalPatch) or q < p or np.any(y[at] != x) or np.any(n[at] < m + q - p):
            raise ValueError("the mesh is not a refinement of the other one")
        i, j, v = _core.refine(U, p, V, q)
        r.append(sp.csr_matrix((v, (i, j)), shape=(len(V) - q - 1, len(U) - p - 1)))
    C = sp.csr_matrix(sp.kron(*r))
    return sp.diags(1 / b.w.ravel()) @ C @ sp.diags(a.w.ravel()) if rational else C


# ---- displacements on a finer mesh ----
def transfer(coarse, fine):
    """Matrix from the unknowns of a model to those of a model refined from it, for the same fields.

    Parameters
    ----------
    coarse, fine : Shell or Structure
        The models.

    Returns
    -------
    scipy.sparse.csr_matrix
        Shape (fine.n, coarse.n).

    Raises
    ------
    ValueError
        If an element of the finer model is not a part of an element of the other one.

    Notes
    -----
    An active function of the level l has the coefficient that the B-spline of this level has on an element of the level l in its support. There the coarse field is one polynomial, and its polar form at the knots of the function
    is the coefficient. So every row needs one element, and nothing is solved.
    """
    if len(coarse.shells) != len(fine.shells):
        raise ValueError(f"models with {len(coarse.shells)} and {len(fine.shells)} shells")
    blocks, shear = [], []
    for a, b in zip(coarse.shells, fine.shells):
        C = b.patch._from(a.patch) if isinstance(b.patch, LocalPatch) else _inserted(a.patch, b.patch)
        C = sp.diags(1 / b.patch.w.ravel()) @ C @ sp.diags(a.patch.w.ravel())
        blocks.append(sp.kron(C, sp.identity(3)))
        if a.theory == "shear":
            shear.append(sp.kron(C, sp.identity(2)))
    return sp.block_diag(blocks + shear, format="csr")


# ---- results whose error is estimated ----
class Compliance:
    """Work of the loads f . d of the linear analysis."""

    def _solve(self, model):
        return model.static()

    def _value(self, s):
        return s.compliance

    def _dual(self, s, d):
        return s.f

    def __repr__(self):
        return "compliance"


class Displacement(Compliance):
    """Displacement of a point in a direction, linear analysis.

    Parameters
    ----------
    uv : tuple of float
        Parameters (u, v) of the point, or its position (x, y, z) in space.
    direction : array_like
        Vector, or ``"x"``, ``"y"``, ``"z"``; the result is its product with the displacement.
    shell : int or str, optional
        Number of the shell, or the tag of its face. By default the first for parameters (u, v), and for a position the one that is there.
    """

    def __init__(self, uv, direction, shell=None):
        self.uv, self.direction, self.shell = tuple(_place(uv)[0].tolist()), _axis(direction), shell

    def _load(self, s):
        uv, i = s.shell._spot(self.uv, self.shell, sided=False)
        return s.shell._k.load([(i, "point", "point", self.direction, *uv[0].tolist())], [])

    def _value(self, s):
        return float(self._load(s) @ s.d)

    def _dual(self, s, d):
        return self._load(s)

    def __repr__(self):
        return f"displacement at {self.uv}" + ("" if self.shell is None else f" of shell {self.shell}")


class StrengthBound(Compliance):
    """Bound of the failure index of the linear analysis, as in :class:`structiga.strength.Strength`.

    Parameters
    ----------
    criterion : structiga.strength.Criterion
        The criterion, also with ``away_from`` or a measure.
    how, parameter, shell : optional
        As in ``static().strength``.

    Notes
    -----
    The points of the bound are those of the given mesh, for the finer model as well. So the estimate is for the error of the stresses at these points. That the index can be larger between the points is not contained, and next to
    a re-entrant corner or a single force the index has no limit: there the loop would go on for ever, use ``away_from``.
    """

    def __init__(self, criterion, how="pnorm", parameter=None, shell=None):
        self.criterion, self.how, self.parameter, self.shell, self._parts = criterion, how, parameter, shell, None

    def _start(self, s):
        from .analyses import _measure, _zone
        from .strength import Strength
        how = Strength(s, self.criterion, None, self.how, self.parameter, self.shell).how
        r = _measure(s.shell, self.criterion, s.d, None, self.shell, how, self.parameter, True, True, 1.0, True)[1]
        zone = _zone(s.shell, self.criterion)
        self._how, self._parts = how, [(i, uv, share, 1.0 if zone is None else zone.factor(s.shell.shells[i].patch.evaluate(uv))) for i, uv, share, _ in r]

    def _evaluate(self, model, d, slope):
        from .analyses import _counted, _factors, _weighted
        r, m = [], self.criterion
        for i, uv, share, one in self._parts:
            x, back = m._at(model.shells[i], d[model._places(i)], uv, True, 1.0)
            v, dv = m._value(x)
            r.append((i, back, v, dv, np.reshape(one, (-1,) + (1,) * (v.ndim - 1)), np.repeat(_counted(share)[0], v[0].size)))
        value, c, _ = _weighted(np.concatenate([(x[2] * x[4]).ravel() for x in r]), np.concatenate([x[5] for x in r]), self._how, self.parameter)
        if not slope:
            return value
        l, k = np.zeros(model.n), 0
        for i, back, v, dv, one, _ in r:
            l[model._places(i)] += back(_factors(c[k:k + v.size].reshape(v.shape) * one, dv)).d
            k += v.size
        return l

    def _value(self, s):
        return self._evaluate(s.shell, s.d, False)

    def _dual(self, s, d):
        return self._evaluate(s.shell, d, True)

    def __repr__(self):
        return f"bound of {self.criterion!r}"


class PointResult(StrengthBound):
    """A stress, strain, force or moment per length, or a failure index at one point, linear analysis.

    Parameters
    ----------
    measure : structiga.measures.Measure
        What is measured, for example ``measures.von_mises(1.0)`` or ``measures.moment(1)``.
    uv : tuple of float
        Parameters (u, v) of the point, or its position (x, y, z) in space.
    shell : int or str, optional
        Number of the shell, or the tag of its face, as for :class:`Displacement`. A position on a joint needs it.

    Notes
    -----
    A measure with several places at a point, such as the faces of the plies, gives the largest of them on the first mesh, and the same place on the finer one. At a corner or under a force at a point stresses can have no limit; then the estimates do
    not fall with the elements. Stresses on the line of a joint are those of the side `shell`.
    """

    def __init__(self, measure, uv, shell=None):
        self.measure, self.uv, self.shell, self._place = measure, _place(uv)[:1], shell, None

    def _start(self, s):
        self._place = int(np.argmax(self._evaluate(s.shell, s.d, None)))

    def _evaluate(self, model, d, slope):
        from .analyses import _factors
        uv, i = model._spot(self.uv, self.shell)
        x, back = self.measure._at(model.shells[i], d[model._places(i)], uv, True, 1.0)
        v, dv = self.measure._value(x)
        if slope is None:
            return np.ravel(v)
        if not slope:
            return float(np.ravel(v)[self._place])
        l, one = np.zeros(model.n), np.zeros(v.size)
        one[self._place] = 1
        l[model._places(i)] = back(_factors(one.reshape(v.shape), dv)).d
        return l

    def __repr__(self):
        return f"{self.measure!r} at {tuple(self.uv[0].tolist())}" + ("" if self.shell is None else f" of shell {self.shell}")


class BucklingLoad:
    """Load factor of linear buckling.

    Parameters
    ----------
    number : int, optional
        Number of the eigenvalue, 0 for the lowest.
    """

    def __init__(self, number=0):
        self.number = int(number)

    def __repr__(self):
        return f"buckling load {self.number}"


class Frequency(BucklingLoad):
    """Angular natural frequency.

    Parameters
    ----------
    number : int, optional
        Number of the frequency, 0 for the lowest.
    """

    def __repr__(self):
        return f"frequency {self.number}"


class Estimate:
    r"""Error of a result of a model, estimated with a model that has all elements halved. Made by :func:`estimate`.

    Attributes
    ----------
    value : float
        The result of the model.
    error : float
        `corrected` less `value`, with its sign.
    corrected : float
        The result of the finer model, without the error by the penalty of its joints (:func:`joint_error`).
    margin : float
        A cautious figure for the distance to the exact result: twice the size of `error`, or more where the errors by the elements and by the penalty of the joints cancel, then the larger of the two. Measured on nine structures, see
        the page "Local refinement and error estimates".
    joints : float
        The part of `error` that comes from the penalty of the joints of the model, :func:`joint_error`.
    indicators : list of numpy.ndarray
        For every shell the share of every element in the error, not negative.
    unknowns, fine_unknowns : int
        Sizes of both models.
    model, finer : Shell or Structure
        Both models.
    goal : object
        The result.

    Notes
    -----
    For a result J, linear or linearised, with the solution d, the adjoint state z of J and the matrix K,

    .. math::

        J(d_{h/2}) - J(d_h) = (z_{h/2} - z_h) \cdot r, \qquad r = f - K_{h/2}\, d_h ,

    where the solutions of the model are written with the functions of the finer one. This is the dual weighted residual [1]_ with the finer model in the place of the exact adjoint state. Each function of the finer model has one term of this sum: its
    residual times its coefficient. These terms are given to the elements in the support of the function. The functions have the sum 1, so no derivatives and no jumps of forces are needed, and joints and supports are contained.

    **This is not a bound.** It is the distance to the finer model. If the error falls by the factor q with halved elements, the estimate is the share 1 - 1/q of the true error: nearly all of it for smooth solutions, a half for an error
    of the first order. At re-entrant corners the order can be lower: a third was measured for a supported plate with a corner of 270 degrees. `margin` is twice the estimate for this reason. A buckle or a stress peak that neither mesh sees is missed. The bound of the failure index is taken at fixed points. The error of the shell theory is not
    contained. That by the penalty of the joints is, see :func:`joint_error`.

    References
    ----------
    .. [1] R. Becker and R. Rannacher, "An optimal control approach to a posteriori error estimation in finite element methods", *Acta Numerica* 10 (2001) 1-102. doi:10.1017/S0962492901000010
    """

    def __init__(self, model, finer, goal, value, corrected, indicators, joints=0.0):
        self.model, self.finer, self.goal, self.value, self.corrected, self.indicators = model, finer, goal, float(value), float(corrected), indicators
        self.error, self.unknowns, self.fine_unknowns = self.corrected - self.value, model.n, finer.n
        self.joints = float(joints)
        self.margin = self._margin(2.0)

    def _margin(self, safety):
        return max(safety * abs(self.error), abs(self.joints), abs(self.error - self.joints))

    def __repr__(self):
        return f"Estimate({self.goal!r} = {self.value:.6g}, error {self.error:.2g}, {self.unknowns} unknowns)"

    def elements(self, share=0.6):
        """The fewest elements that have together a given share of the sum of the indicators.

        Parameters
        ----------
        share : float, optional
            Between 0 and 1. 0.6 by default.

        Returns
        -------
        dict
            Numbers of the elements for every shell that has some, as ``refined(elements=...)`` takes them.

        Raises
        ------
        ValueError
            If the share is not between 0 and 1.
        """
        if not 0 < share <= 1:
            raise ValueError(f"share {share}: it must be positive and at most 1")
        a = np.concatenate(self.indicators)
        o = np.argsort(-a, kind="stable")
        c = np.cumsum(a[o])
        if not c[-1] > 0:
            return {}
        take = np.zeros(len(a), bool)
        take[o[:np.searchsorted(c, share * c[-1] * (1 - 1e-12)) + 1]] = True
        parts = np.split(take, np.cumsum([len(x) for x in self.indicators])[:-1])
        return {i: np.flatnonzero(p) for i, p in enumerate(parts) if p.any()}


def _shares(model, fine, terms):
    """Terms of the sum, one for every free unknown of the finer model, on the elements of the model."""
    Z = sp.csc_matrix(fine.reduction[0])
    big = sp.csc_matrix(abs(Z))
    main = np.zeros(Z.shape[1], int)                            # the unknown to which a free one belongs
    col = np.repeat(np.arange(Z.shape[1]), np.diff(big.indptr))
    o = np.lexsort((big.data, col))
    main[col[o]] = big.indices[o]
    each, r = np.bincount(main, np.abs(terms), fine.n), []
    for i, (a, b) in enumerate(zip(model.shells, fine.shells)):
        x = each[fine._places(i)]
        n = b.patch.n
        x = x[:3 * n].reshape(-1, 3).sum(1) + (x[3 * n:].reshape(-1, 2).sum(1) if len(x) > 3 * n else 0)
        _, count, ids, _, _ = b.patch._leaf
        leaf = np.repeat(np.arange(len(count)), count)
        full = _filled(b)[leaf]                                 # elements without material get nothing
        weight = np.bincount(ids[full], minlength=n)
        B = b.patch.boxes
        up = a.patch.element_at((B[:, :2] + B[:, 2:]) / 2)
        r.append(np.bincount(up[leaf[full]], x[ids[full]] / weight[ids[full]], len(a.patch.boxes)))
    return r


def _bonds(model):
    """Stiffness and prescribed forces of the joints and penalty supports alone: the kernel adds them to the shells, whose matrices are known."""
    if not getattr(model, "_links", None):
        return None
    K = [sp.coo_matrix(s.calc_K0()) for s in model.shells]
    at = [np.asarray(model._places(i)) for i in range(len(K))]
    S = sp.coo_matrix((np.concatenate([k.data for k in K]), (np.concatenate([a[k.row] for a, k in zip(at, K)]), np.concatenate([a[k.col] for a, k in zip(at, K)]))), shape=(model.n, model.n))
    p = model._k.prescribed() if any(np.any(l["value"]) for l in model._links) else np.zeros(model.n)
    k = model._k
    k.penalty_only = True                                       # joints by Nitsche's method have no such error
    try:
        K = model.calc_K0()
    finally:
        k.penalty_only = False
    return sp.csr_matrix(K - S.tocsr()), p


def joint_error(model, goal, state=None):
    r"""Error of a result by the penalty of the joints and supports, on the mesh as it is.

    Parameters
    ----------
    model : Shell or Structure
        The model, without contacts.
    goal : Compliance, Displacement, PointResult, StrengthBound, BucklingLoad or Frequency
        The result.
    state : object, optional
        The result of ``model.static()``, ``model.buckling()`` or ``model.frequencies()``, if it is there already.

    Returns
    -------
    float
        What has to be added to the result; 0 without joints.

    Raises
    ------
    ValueError
        For a buckling load under loads that follow the shell and are not conservative.

    Notes
    -----
    A joint with the stiffness :math:`k = \alpha D / h` opens by its force divided by k. For smooth solutions this is an error of the first order in h whatever the degree, about :math:`h / (\alpha L)`, and the elements have the order 2 (p - 1). Let :math:`K_j` be
    the stiffness of the joints alone and :math:`f_j` their forces from prescribed displacements. A step of the method of multipliers applies the forces of the joints once more as loads. Its effect on a result with the adjoint state z is, to the first order,

    .. math::

        \delta J = -z \cdot (K_j d - f_j), \qquad \delta \omega^2 = \phi^T K_j \phi \ \text{for}\ \phi^T M \phi = 1, \qquad \delta \lambda = \phi^T K_j \phi + \lambda\, \phi^T K_G(\delta d)\, \phi \ \text{for}\ \phi^T K_G \phi = -1 .

    The rest is of the second order in :math:`1 / \alpha`. The price is one or two products with matrices and one solution with known factors. :func:`estimate` contains this on the finer mesh.
    """
    if isinstance(goal, (Frequency, BucklingLoad)):
        i, sway = goal.number, isinstance(goal, Frequency)
        s = state or (model.frequencies(i + 1) if sway else model.buckling(i + 1))
        if sway:
            return _joint_shift(model, s.modes[:, i], float(s.values[i]), model.calc_M(s.rotary), None)
        if s._left is not None:
            raise ValueError("the loads that follow the shell are not conservative: no estimate for this buckling load")
        load = lambda u: model.calc_KG(u, s._with)
        return _joint_shift(model, s.modes[:, i], float(s.values[i]), model.calc_KL() - load(s._grow.d) if model.follower else -load(s._grow.d), (s.prebuckling, load, s._steady, s._grow))
    s = state or goal._solve(model)
    if isinstance(goal, StrengthBound):
        goal._start(s)
    return _joint_change(model, goal, s)


def _joint_change(model, goal, s):
    b = _bonds(model)
    return 0.0 if b is None else -float(s.adjoint(goal._dual(s, s.d)) @ (b[0] @ s.d - b[1]))


def _joint_shift(model, v, x, B, stress):
    """Change of the frequency x, or of the load factor x with the solution before the buckling and the function for the geometric stiffness in `stress`. K v = x B v or x^2 B v."""
    b = _bonds(model)
    if b is None:
        return 0.0
    e, n = v @ (b[0] @ v), v @ (B @ v)
    if stress is None:
        return float(np.sqrt(x * x + e / n) - x)
    t, load, steady, grow = stress                              # the solution before the buckling, and its parts by the constant and the growing loads
    e = e - x * (v @ (load(t.adjoint(b[0] @ grow.d - b[1])) @ v))
    return float((e - (0.0 if steady is None else v @ (load(t.adjoint(b[0] @ steady.d)) @ v))) / n)


def _solve(Z):
    from .analyses import _lu
    return _lu(Z.T @ Z).solve


@quiet()
def estimate(model, goal, state=None):
    """Error of a result, estimated with all elements halved, and the elements to which it belongs.

    Parameters
    ----------
    model : Shell or Structure
        The model, without contacts.
    goal : Compliance, Displacement, PointResult, StrengthBound, BucklingLoad or Frequency
        The result.
    state : object, optional
        The result of ``model.static()``, ``model.buckling()`` or ``model.frequencies()``, if it is there already.

    Returns
    -------
    Estimate
        Estimate with its sign, the corrected value and one indicator per element.

    Raises
    ------
    TypeError
        If `goal` is none of the results.
    ValueError
        If the model has contacts or cannot be repeated on a finer mesh.

    Notes
    -----
    The price is one factorisation of a model with about four times as many unknowns, so one estimate costs more than the analysis. In return `corrected` is a better result. See :class:`Estimate` for the equations and for what the estimate does not see.
    """
    if not isinstance(goal, (Compliance, BucklingLoad)):
        raise TypeError(f"goal {goal!r}: one of the results of this module is needed, with parentheses, for example Displacement(place, direction), PointResult(measure, place), BucklingLoad() or Frequency()")
    if model._contacts:
        raise ValueError("the error is estimated for linear analyses: the model has contacts")
    fine = rebuilt(model, [s._divided(np.arange(len(s.patch.boxes))) for s in model.shells])
    E, Z = transfer(model, fine), fine.reduction[0]
    coordinates = _solve(Z)
    free = lambda v: coordinates(Z.T @ v)
    if isinstance(goal, BucklingLoad):
        return _eigenvalue(model, fine, goal, state, E, Z, free)
    s, t = state or goal._solve(model), goal._solve(fine)
    if isinstance(goal, StrengthBound):
        goal._start(s)
    d = E @ s.d
    z, y = s.adjoint(goal._dual(s, s.d)), t.adjoint(goal._dual(t, d))
    terms = (Z.T @ (t.f - t.K @ d)) * free(y - E @ z)
    return Estimate(model, fine, goal, goal._value(s), goal._value(t) + _joint_change(fine, goal, t), _shares(model, fine, terms), _joint_change(model, goal, s))


def _eigenvalue(model, fine, goal, state, E, Z, free):
    from . import gradients as gr
    from .analyses import _lu, _prestressed
    i, sway = goal.number, isinstance(goal, Frequency)
    s = state or (model.frequencies(i + 1) if sway else model.buckling(i + 1))
    if i >= len(s.values):
        raise ValueError(f"eigenvalue {i} was not computed: there are {len(s.values)}")
    value, v = float(s.values[i]), E @ s.modes[:, i]
    if sway:
        A, B, lam = fine.calc_K0(), -fine.calc_M(s.rotary), value**2
    else:
        if s._left is not None:
            raise ValueError("the loads that follow the shell are not conservative: no estimate for this buckling load")
        t = fine.static()
        load = lambda u: fine.calc_KG(u, s._with) - (fine.calc_KL() if fine.follower else 0 * t.K)
        steady, grow = t._split()
        A, B, lam = _prestressed(fine, t.K, steady, s._with), load(grow.d), value
        u = E @ s._grow.d
        A_coarse = A if steady is None else A + fine.calc_KG(E @ s._steady.d - steady.d, s._with)
    a, b, q = sp.csr_matrix(Z.T @ A @ Z), sp.csr_matrix(Z.T @ B @ Z), free(v)
    lu, mu = _lu(a + lam * (1 + 1e-7) * b), lam
    for _ in range(12):                                         # inverse iteration from the coarse mode; the quotient has the square of its error
        q = lu.solve(b @ q)
        q /= np.sqrt(abs(q @ (a @ q)))
        last, mu = mu, -(q @ (a @ q)) / (q @ (b @ q))
        if abs(mu - last) < 1e-11 * abs(mu):
            break
    w = Z @ q
    # the iteration stays near the coarse mode; the finer model may have another mode below, which the coarse one was too stiff to show
    found = fine.frequencies(i + 1, s.rotary) if sway else fine.buckling(i + 1, s._with)
    low = found.values[i]**2 if sway else found.values[i]
    if abs(mu - low) > 1e-6 * abs(low):
        mu, w = low, found.modes[:, i]
        w = w / np.sqrt(abs(w @ (A @ w)))
    v = v / np.sqrt(abs(v @ (A @ v)))
    w = w * np.sign(w @ (A @ v))
    # in terms of the change of the eigenvalue: lam (w - v) . (A + lam B) v for modes with v . A v = 1
    if sway:
        new = float(np.sqrt(mu))
        new += _joint_shift(fine, w, new, -B, None)
        terms = 0.5 * value * (Z.T @ (A @ v + lam * (B @ v))) * free(w - v)
    else:
        new = float(mu)
        terms = lam * (Z.T @ (A_coarse @ v + lam * (load(u) @ v))) * free(w - v)
        terms = np.abs(terms)
        m = s.modes[:, i] / np.sqrt(abs(s.modes[:, i] @ (s._K @ s.modes[:, i])))
        new += _joint_shift(fine, w, new, -B, (t, lambda u: fine.calc_KG(u, s._with), steady, grow))
        for factor, a, b in ((lam**2, grow, s._grow), (lam, steady, s._steady)):         # and by the stresses before the buckling
            if a is not None:
                l, z = factor * gr.d_KG(fine, a.d, w, w, s._with).d, s.prebuckling.adjoint(factor * gr.d_KG(model, b.d, m, m, s._with).d)
                terms = terms + np.abs((Z.T @ (a.f - t.K @ (E @ b.d))) * free(t.adjoint(l) - E @ z))
    return Estimate(model, fine, goal, value, new, _shares(model, fine, terms), joint_error(model, goal, s))


class Adapted:
    """Result of :func:`adapt`.

    Attributes
    ----------
    model : Shell or Structure
        The last model, on which the last estimate was made.
    estimate : Estimate
        The last estimate.
    history : list of tuple
        (unknowns, value, estimated error) of every mesh.
    reached : bool
        Whether the tolerance was reached.
    """

    def __init__(self, estimate, history, reached):
        self.model, self.estimate, self.history, self.reached = estimate.model, estimate, history, reached

    def __repr__(self):
        return f"Adapted({self.estimate!r}, {len(self.history)} meshes, tolerance {'reached' if self.reached else 'not reached'})"


@quiet()
def adapt(model, goal, tolerance, share=0.6, most=12, unknowns=200_000, safety=2.0):
    r"""Divide the elements to which the error belongs until the estimated error is below a tolerance.

    Parameters
    ----------
    model : Shell or Structure
        The model to start from. Its mesh must see the solution roughly: a buckle must span at least two elements.
    goal : Compliance, Displacement, PointResult, StrengthBound, BucklingLoad or Frequency
        The result.
    tolerance : float
        Relative error of the result.
    share : float, optional
        Share of the indicators of the elements that are divided in each step. 0.6 by default.
    most : int, optional
        Largest number of meshes. 12 by default.
    unknowns : int, optional
        No mesh with more unknowns than this is made. 200000 by default.
    safety : float, optional
        The estimate times this number is compared with the tolerance, as in the `margin` of :class:`Estimate`. 2 is right for an error that halves with the elements, the slowest that is common.

    Returns
    -------
    Adapted
        Last model with its estimate, and the history.

    Raises
    ------
    ValueError
        If the tolerance, the share or the safety is not possible.

    Warns
    -----
    RuntimeWarning
        If the tolerance is not reached.

    Notes
    -----
    Elements are chosen by their share of the sum of all indicators (Doerfler's criterion [1]_). The tolerance is met by the estimate, not by a proof; see :class:`Estimate`.

    References
    ----------
    .. [1] W. Doerfler, "A convergent adaptive algorithm for Poisson's equation", *SIAM Journal on Numerical Analysis* 33 (1996) 1106-1124. doi:10.1137/0733054

    Examples
    --------
    >>> import structiga as si
    >>> P = si.Patch([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], 1).refine((3, 3), (4, 4))
    >>> s = si.Shell(P, si.isotropic(70e9, 0.3, 0.01))
    >>> s.clamp("u0")
    >>> s.add_edge_force("u1", (0, 0, 1))
    >>> si.refinement.adapt(s, si.refinement.Compliance(), 1e-3).reached
    True
    """
    if not tolerance > 0 or not safety >= 1 or not 0 < share <= 1:
        raise ValueError(f"tolerance {tolerance}, safety {safety}, share {share}: the tolerance must be positive, the safety at least 1, the share between 0 and 1")
    history, e = [], None
    while True:
        try:
            e = estimate(model, goal)
        except ValueError as err:                               # at a singular place the levels run out: the last estimate stands
            if e is None or "levels over" not in str(err):
                raise
            model = e.model
            warnings.warn(f"{goal!r}: the elements at a singular place cannot be divided further, the tolerance {tolerance:g} is not reached with {model.n} unknowns and {len(history)} meshes", RuntimeWarning, stacklevel=2)
            return Adapted(e, history, False)
        history.append((model.n, e.value, e.error))
        if e._margin(safety) <= tolerance * abs(e.corrected):
            return Adapted(e, history, True)
        more = e.elements(share)
        if len(history) < most and more:
            try:
                new = rebuilt(model, [s._divided(more[i]) if i in more else s.patch for i, s in enumerate(model.shells)])
            except ValueError as err:
                if "levels over" not in str(err):
                    raise
                new = None
            if new is not None and new.n <= unknowns:
                model = new
                continue
        warnings.warn(f"{goal!r}: the estimated error is {abs(e.error / e.corrected):.2g} (by the joints {abs(e.joints / e.corrected):.2g}), the tolerance {tolerance:g} with the safety {safety:g} is not reached with {model.n} unknowns and {len(history)} meshes", RuntimeWarning, stacklevel=2)
        return Adapted(e, history, False)
