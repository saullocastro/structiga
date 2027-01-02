r"""What a user should hear without asking: the mesh is too coarse for a result, or a soft support of a shell with transverse shear is much softer than that of the handbooks.

The analyses :meth:`structiga.Shell.static`, ``buckling``, ``frequencies`` and ``nonlinear`` and the ``strength`` of their results call :func:`look` themselves; ``harmonic``, ``random`` and ``transient`` call :func:`motion`. Every warning comes once for a model. One with the same mesh, supports and kinds of loads hears it again if its shape differs by more than 4 % of its size, the thickness by a factor of more than 1.4, or if the loads act in another direction, but not at the end of a chain of small steps: so an optimisation does not repeat it, except after a leap. To switch them off:
``warnings.simplefilter("ignore", si.AccuracyWarning)``; the estimates are then not computed.

Notes
-----
*Mesh.* The strains :math:`e` of the solution are fitted by one smooth field :math:`\hat e` of the functions of the shell, in the way of Zienkiewicz and Zhu [1]_. The ratio

.. math::

    \eta = \int (\hat e - e)^T C\, (\hat e - e)\, dA \Big/ \int e^T C\, e\, dA

is about the relative error of the work of the loads, of a load factor or of a squared frequency, as long as the error comes from strains that change too much from element to element. The limit is 1.5 %. It is found for waves that are too short for the mesh, the case with the largest errors: a cylinder
with an error of 44 % of the buckling load has 3 %, one with 1 % has 1 %. It costs a small part of the analysis and is no estimate to rely on: layers at supports, joints and very coarse meshes hide from it. :func:`structiga.refinement.estimate` solves on a finer mesh and gives the
error of the result itself.

Of ``buckling`` and ``frequencies`` all values that were asked for are looked at (six in models above 5000 unknowns): the first ones can be right to 1 % while the eleventh is 21 % too high. Of ``harmonic`` and ``transient`` it is a number of the states, in time against the largest strain energy, of ``random`` the principal parts of the covariance, weighted with their strain energy.

*Stresses.* The integral does not see the rim of a hole. For the strength the same difference is taken at the point with the largest strain energy, as :math:`\sqrt{\cdot}`, with the limit 5 %: at a hole whose radius has two cubic elements or less. It is above the limit on every mesh where stresses have no limit, as beside a point force or a
re-entrant corner; this is worth knowing as well. The strength is judged at points inside the elements, while the peak is often on an edge: if the largest index at the corners of the elements and on cut outlines, :meth:`structiga.strength.Strength.at_edges`, is more than 10 % above it, this is told too.

*Few elements.* Inside of one element strains are always smooth, so a shell of one or two elements shows nothing: a box beam whose webs are one element of degree 2 has a deflection 23 % too small, the quarter that a parabola misses of a cubic line, and the ratio above is zero. Models up to 3000 unknowns, and up to 10 000 with four elements
or less for each shell, are therefore compared with the same model with halved elements: the displacements of ``static``, with :func:`mesh_error`, and all load factors and frequencies that were asked for; for ``nonlinear`` the linear solution under the same loads. The limit is 2 %. In 130 cases, plates, webs, box, I and T beams, stiffened panels, arches, roofs, tanks and tubes
with degree 2 to 4, the change of displacements and frequencies was mostly 0.5 to 1 times the true error where this was above 2 %, for load factors on very coarse meshes down to a fifth, and no warning was false; errors up to about 4 %, or 6 % in shells of one element, can pass. A singular stress, as beside holes smaller than the elements, hides more: a channel with three holes was 2.1 % too stiff and changed by 0.9 %.
For ``static`` the forces and moments are compared as well, for they can be wrong while the displacements are right: in a tube with R / h = 50 and the length 4 R under a side load, with 14 cubic elements along it, N11 was twice the true one at 0.14 R from the clamp, and halved elements moved the displacements by 1.6 %. The measure is :math:`\sqrt{\Delta N^T A^{-1} \Delta N}` for the forces, and the same with D for the moments, relative to the value that 1 % of the area passes; forces or moments that strain the section less than a tenth
of the other kind do not count. Places without a limit must not give an alarm: points closer than the radius of an element to a corner, a point force, a spring, or an end of a joint or of a support along a curve are left out, and the change must be above the limit of 10 % on 2 % of the area. In 158 cases (``verification/coarse_forces.py``: tubes, plates, beams, ribs, roofs, arches, bowls, plates with holes and notches), judged on meshes with 8 or 16 times as many elements in each direction, 98 had forces wrong by more than 10 % there, and ``static`` spoke in 93 of them;
the errors of the 5 others were 10 to 14 %. One alarm was false, at an error of 9 %. Of the 78 cases with displacements right to 2 % it found 17 of 21. Narrower layers pass, and so do single components that are small beside the others: with 16 elements the tube above had N11, a quarter of N22, wrong by 25 % and the moment at the clamp by half, without a word. Each component by its own size was tried: it warned of beams and strips that nobody calls coarse, and missed more.

The finer model takes three to eight times the time of the analysis, once for each model. So a smaller one is asked first: the same equations with the functions of elements twice as large, which are combinations of those of the model, or of one degree less where there is only one element. If this changes the displacements by less than 1 % and the forces by less than 12 %, halved elements change them less, and the finer model is not made. This held in all 33 of 168 cases where it was so: the forces changed by 7 % at most. It is not done with holes smaller than two elements, which hide from both meshes.

*Layers at supports.* In a curved shell the bending beside a clamped edge dies out over about :math:`\sqrt{R h}`. Elements that are much larger smooth it away, and the smooth field with it: the work of the loads is right to 1 %, but the ring forces and the displacements
nearby are not. The reaction of the clamp gives it away, see the next paragraph: more than 45 % of the moment, in the measure `share`, is missing. In flat webs this is a peak at a corner that harms nothing, so it is the reason that is named if the comparison with halved elements finds an error, and a sign of its own only where there is no such comparison.

*Moments at clamped edges.* An edge is the worst place to read a moment: the strains come from the elements on one side only, their error is there of the order p - 1, and a layer at the edge is steepest there. The two estimates above do not see it, since the smooth field has the same error and the layer
has little energy. But the moment is known a second time, as the reaction :math:`r = K d - f` of the clamp: for any displacement v that turns the edge by :math:`\theta` without moving it or breaking another support, :math:`r \cdot v = \int M_n \theta\, dL`, with an error of about the order 2 (p - 1). :func:`support_moments` takes the turn that is nearest to
the moment :math:`M_h` that was read, :math:`\theta \approx M_h`, so that nothing is inverted and the peaks at corners with a free edge cannot spread; where the rotation is held by a penalty or by Nitsche's method, the moment of the support is compared at its points. The difference to :math:`\int M_h \theta\, dL` is the error, divided by the moment, or, as `share`, by the one that would
strain the section as much as the most strained place of the shell. In 40 cases, plates, skew and twisted ones, tubes, tanks and a box with 4 to 32 elements of degree 3 and 4, the estimate was 1 to 1.8 times the error, measured with a much finer mesh, wherever it was above the limit; beside free edges, where the moment has a peak at the corner, it can be several times an error of less than 1 %. No warning was false. One was missing: a skew plate with 4 elements, two clamps and an error of 10 %. The limit for `share` is 3 %. The analysis itself stays silent, for its displacements and its work may be good to four digits all the same; those hear it who read
``resultants`` or ``stresses`` on such an edge from ``static().d``, or ask for the strength while the moment of the edge gives more than half of the largest strains.

*Elastic foundations.* A foundation holds the displacement itself, over the length :math:`(4 D / k)^{1/4}`. Elements that are much larger smear the dimple below a load or the part that lifts off, and the strains of such a solution are small and smooth: a tank whose edge rose by 29 mm on 6 elements
and by 45 mm on fine ones passed the first estimate, and so did a strip whose waves of buckling were half as long as its elements, with a load factor 39 % too large. So results on a foundation are computed again with halved elements, up to 10 000 unknowns. For ``static``, and for ``nonlinear`` with the linear solution under the same loads, :func:`foundation_error` compares the
displacements; for ``buckling`` and ``frequencies`` it is the first value. The limit is 3 %. This costs several times the analysis, so it is done once for each model, and again where the foundation got another pattern, as in a loop that removes it where it pulls.

*Vibrations about a linear state.* ``state=model.static()`` has the stresses of the loads and the first effect of their displacements, not the second one, which is as large where the shell bends: a cantilever whose end sinks by a quarter of its thickness had a frequency 25 % too low, while the true one does not change. The missing part of the stiffness,
:math:`Q = K_T(d) - K - K_G(d)`, is compared with the whole one in the modes, :math:`\phi^T Q\, \phi / \omega^2`. The limit is 3 %; below it the frequencies of 25 plates, strips and cylinders, also near buckling, were right to 1.6 %.

*Soft supports.* See :meth:`structiga.Shell.fix`. The limit is 2 %.

References
----------
.. [1] O. C. Zienkiewicz and J. Z. Zhu, "A simple error estimator and adaptive procedure for practical engineering analysis", *International Journal for Numerical Methods in Engineering* 24 (1987) 337-357. doi:10.1002/nme.1620240206
"""
import contextlib
import inspect
import os
import sys
import warnings
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import _core
from .sparse import Factor, reduced

MESH, HALF, STRESS, RIM, SOFT, EDGE, LAYER, BED, BENT = 0.015, 0.02, 0.05, 0.1, 0.02, 0.03, 0.45, 0.03, 0.03  # limits
FORCE, AREA, PEAK, PART = 0.1, 0.02, 0.01, 0.1                  # forces and moments: limit of their change, share of the area that must be above it, share that is above the largest value, and what counts beside the other kind
SMALL = 3000                                                    # unknowns up to which a result is compared with that of halved elements
FINE = 10_000                                                   # unknowns up to which a result on a foundation is compared with that of halved elements
KEPT = 256                                                      # kinds of meshes and results that are remembered
LARGE = 40_000                                                  # unknowns above which nobody is surprised by a coarse mesh, and the time counts
_off, _seldom = [False], [False]


class AccuracyWarning(UserWarning):
    """A result is less accurate, or a support softer, than a user may expect: see :mod:`structiga.checks`."""


PLACES = "where", "uv", "edge", "edges", "place", "shell", "shells", "patch", "faces", "curve", "curves"      # arguments that say where something is


def _numbers(x):
    """An argument of a call as its kind and its numbers."""
    if x is None or isinstance(x, (str, bool)):
        return x, []
    if hasattr(x, "midpoint"):                                  # an edge of a CAD shape
        return type(x).__name__, [float(y) for y in x.midpoint]
    if type(x) in (list, tuple):
        r = [_numbers(y) for y in x]
        return tuple(k for k, _ in r), [y for _, v in r for y in v]
    try:
        y = np.asarray(x, float)
        return y.shape, y.ravel().tolist()
    except (TypeError, ValueError):
        code = getattr(x, "__code__", None)                     # a function that the same line of a program makes again and again
        return (type(x).__name__, code.co_filename, code.co_firstlineno, code.co_name) if code is not None else type(x).__name__, []


def _design(model, loads=True):
    """What tells one model from another: what cannot change in an optimisation, as a key, and what changes a little from step to step, as one vector in which a difference of 1 is another model."""
    kinds, numbers = [], {}
    P = np.concatenate([s.patch.P.reshape(-1, 3) for s in model.shells])
    size = max(np.linalg.norm(np.ptp(P, 0)), 1e-300)
    for i, m in enumerate([*model.shells, *([] if model.shells[0] is model else [model])]):
        for name, args, given in m._log:
            if name == "_on_shell":
                (i, name, args, given), of = args, model.shells[args[0]]
            else:
                of = m
            load = name.startswith("add_") and name not in ("add_support", "add_spring", "add_joint", "add_mass", "add_contact", "add_foundation") or name == "hold_loads"
            if load and not loads:
                continue
            names = list(inspect.signature(getattr(type(of), name)).parameters)[1:]
            for k, x in (*zip(names, args), *given.items()):
                kind, v = _numbers(x)
                kinds.append((i, name, k, kind))
                numbers.setdefault((name, k in PLACES), []).extend(v)
    part = [(P - P.mean(0)).ravel() / (0.04 * size)]            # 4 % of the size
    for (_, place), v in numbers.items():
        v = np.array(v)
        part.append(v / (0.1 * max(np.abs(v).max(initial=0), 1e-300)) if place else v / (0.3 * max(np.linalg.norm(v), 1e-300)))
    for s in model.shells:
        C = np.mean(s._laws[0].C, 0) if s._varies else np.asarray(s.section.C)[:6, :6]
        A, D = C[:3, :3] / np.trace(C[:3, :3]), C[3:, 3:] / np.trace(C[3:, 3:])
        part += [[np.log2(np.trace(C[3:, 3:]) / np.trace(C[:3, :3]) / size**2)], A.ravel() / 0.3, D.ravel() / 0.3]              # 1.4 times the thickness, or other directions of the fibres
    key = model.n, len(model.shells), tuple(s.theory for s in model.shells), tuple((s.patch.p, s.patch.q, len(s.patch.U), len(s.patch.V)) for s in model.shells)
    return (*key, hash(repr(kinds))), np.nan_to_num(np.concatenate(part)).astype(np.float32)


class _Seen:
    """What was looked at or told. A model is known if one with the same mesh, supports and kinds of loads was seen whose shape, sections and loads differ little from its own, or if a chain of small steps leads there, as in an optimisation."""

    def __init__(self):
        self.of = OrderedDict()

    def __bool__(self):
        return bool(self.of)

    def clear(self):
        self.of.clear()

    def knows(self, design, *what):
        rows = self.of.get((what, design[0]), ())
        for r in rows:
            if any(len(x) == len(design[1]) and np.abs(x - design[1]).max(initial=0) < 1 for x in r):
                r[1] = design[1]                                # the place where it was seen first, and that of the last step
                return True
        return False

    def add(self, design, *what):
        self.of.setdefault((what, design[0]), []).append([design[1], design[1]])
        self.of.move_to_end((what, design[0]))
        while len(self.of) > KEPT:
            self.of.popitem(last=False)

    def drop(self, design, *what):
        """Take back the last `add`."""
        rows = self.of[what, design[0]]
        rows.pop()
        if not rows:
            del self.of[what, design[0]]


_seen = _Seen()


@contextlib.contextmanager
def quiet():
    """No checks inside this block, for solutions of which the user does not see anything."""
    before, _off[0] = _off[0], True
    try:
        yield
    finally:
        _off[0] = before


@contextlib.contextmanager
def seldom():
    """No comparison with halved elements inside this block, for solutions on which another one is built that is compared itself."""
    before, _seldom[0] = _seldom[0], True
    try:
        yield
    finally:
        _seldom[0] = before


def _wanted():
    if _off[0]:
        return False
    for action, message, kind, module, _ in warnings.filters:   # the first that fits decides
        if message is None and module is None and issubclass(AccuracyWarning, kind):
            return action != "ignore"
    return True


def _recovered(s, d, linear):
    """At the quadrature points of a shell: areas, twice the densities of the strain energy with that of a held temperature, and those of the difference to a smooth field."""
    (uv, w), P = s.points, s.patch
    R, X = P.functions(uv), P.P.reshape(-1, 3)
    N, J, e = R[0], w * np.linalg.norm(np.cross(R[1] @ X, R[2] @ X), axis=1), s.strains(d, uv, linear)[0]
    M, b = sp.csr_matrix(N.T @ sp.diags(J) @ N), N.T @ (J[:, None] * e)
    D = M.diagonal()
    D = np.where(D > 1e-12 * D.max(), 1 / np.maximum(D, 1e-300), 0)[:, None]
    x, r = 0 * b, b                                             # conjugate gradients: the few steps are enough for an estimate, and need no factors
    p, rz = D * r, np.sum(r * D * r, 0)
    for _ in range(12):
        q = M @ p
        a = rz / np.maximum(np.sum(p * q, 0), 1e-300)
        x, r = x + a * p, r - a * q
        p, rz = D * r + np.sum(r * D * r, 0) / np.maximum(rz, 1e-300) * p, np.sum(r * D * r, 0)
    if s._varies:
        c = s._laws[0]
        work = lambda y: np.einsum("ij,ijk,ik->i", y[:, :6], c.C, y[:, :6]) + (np.einsum("ij,ijk,ik->i", y[:, 6:], c.shear, y[:, 6:]) if y.shape[1] == 8 else 0.0)
    else:
        work = lambda y: np.einsum("ij,jk,ik->i", y, s._stiffness, y)
    heat = 0.0
    if any(float(t) for t in s._warmth()):                      # energy of the held temperature: a heated plate between rigid walls has stresses but no strains, and rounding would be compared with rounding
        T = np.array(s._warmth(), float)
        n = (s._laws[0].heat if s._varies else s.section.heat) @ T
        C = s._laws[0].C if s._varies else np.asarray(s.section.C)[:6, :6]
        heat = np.einsum("...i,...i->...", n, np.linalg.solve(C, n[..., None])[..., 0])
    return J, work(e) + heat, work(N @ x - e)


def roughness(model, d, linear=True):
    """How much the strains of a solution change from element to element, by their energy.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : array_like
        Displacements or a mode, shape (n,).
    linear : bool, optional
        Take the linear strains. True by default.

    Returns
    -------
    tuple of float
        The ratio of the whole model, about the relative error of an energy, and its square root at the point with the largest strain energy, a measure for the stresses there.

    Examples
    --------
    >>> import structiga as si
    >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=8), si.isotropic(70e9, 0.3, 0.01, 2700))
    >>> plate.fix(["u0", "u1", "v0", "v1"])
    >>> mode = plate.frequencies(1).modes[:, 0]
    >>> si.checks.roughness(plate, mode)[0] < 1e-4
    True
    """
    return _rough(model, d, linear)[:2]


def _rough(model, d, linear=True):
    """As :func:`roughness`, the energy to which the first number belongs, and twice the largest density of the strain energy."""
    parts = [_recovered(s, d[model._places(i)], linear) for i, s in enumerate(model.shells)]
    whole = sum(J @ e for J, e, _ in parts)
    if model._bedded:                                           # the bed has its part in the work of the loads. Under an even pressure it has all of it, and the strains are rounding
        x = np.asarray(d, float)
        whole += float(x @ (model._soil() @ x))
    _, e, x = max(parts, key=lambda p: p[1].max())
    k = e.argmax()
    return float(sum(J @ x for J, _, x in parts) / max(whole, 1e-300)), float(np.sqrt(x[k] / max(e[k], 1e-300))), float(whole), float(e[k])


def softness(model, d, work):
    """Estimated share of soft supports in the work of the loads or the energy of a mode.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : array_like
        Displacements or a mode, shape (n,).
    work : float
        ``d . K d``.

    Returns
    -------
    float
        Zero without edges whose support was not said to be hard or soft, see :meth:`structiga.Shell.fix`.
    """
    r = 0.0
    for i, s in enumerate(model.shells):
        for e in s._soft_edges:
            k, P = 1 - "uv".index(e[0]), s.patch
            t, a = map(np.asarray, s._rules[k])
            uv = np.full((len(t), 2), ((P.V, P.U)[k][-1 if e[1] == "1" else 0]))
            uv[:, k] = t
            R = P.functions(uv)
            J = np.linalg.norm(R[1 + k] @ P.P.reshape(-1, 3), axis=1)
            g = R[0] @ np.asarray(d)[model._places(i)][3 * P.n:].reshape(-1, 2)[:, k] / J
            c = s.section.at(P, uv, True) if s._varies else s.section
            D, H = np.asarray(c.C)[..., 5, 5], np.trace(np.asarray(c.shear), axis1=-2, axis2=-1) / 2
            r += float(np.sum(np.sqrt(D * H) * a * J * g**2))
    return r / max(abs(work), 1e-300)


def _across(s, d, uv, along):
    """At places on a line with the tangents `along` in the parameters: moment about the line, the direction n x t in the surface, the normal, the length of the tangent."""
    X, R = s.patch.P.reshape(-1, 3), s.patch.functions(uv)
    f = s.strains(d, uv)[1]
    t = along[:, :1] * (R[1] @ X) + along[:, 1:] * (R[2] @ X)
    L = np.linalg.norm(t, axis=1)
    q = np.cross(f[:, 2], t / L[:, None])
    a, b, M = np.sum(q * f[:, 0], 1), np.sum(q * f[:, 1], 1), s._bending(d, uv)
    return a * a * M[:, 0] + b * b * M[:, 1] + 2 * a * b * M[:, 2], q, f[:, 2], L


def _clamped(model, i, number, tilt, d, r):
    """Work of the moment and of the reaction of an exact clamp on the turn of the edge that is nearest to the moment, places and the weights of the integral with that turn; None if other supports leave no turn."""
    s, k, edge = model.shells[i], tilt.k, tilt.edge
    P, at = s.patch, np.arange(model.n)[model._places(i)]
    t, a = map(np.asarray, s._rules[1 - k])
    uv, along = np.full((len(t), 2), (P.U, P.V)[k][-1 if edge[1] == "1" else 0]), np.zeros((len(t), 2))
    uv[:, 1 - k], along[:, 1 - k] = t, 1
    M, q, n, L = _across(s, d[at], uv, along)
    G = P.functions(uv)[1 + k].tocsc()
    most = np.abs(G).max(axis=0).toarray().ravel()
    row = np.setdiff1d(np.flatnonzero(most > 1e-9 * most.max()), P.edge(edge))         # the control points that turn the edge: the second row
    G = G[:, row].toarray()
    out = np.sum(q * (G @ P.P.reshape(-1, 3)[row] - (np.sum(G, 1)[:, None] * P.evaluate(uv))), 1)          # derivative of the place across the edge, along q; a_1 less its part along the edge
    out *= 1 if edge[1] == "1" else -1
    w = a * L
    N = (np.abs(G) * w[:, None]).T @ n
    N /= np.linalg.norm(N, axis=1)[:, None]
    V = sp.csr_matrix((N.ravel(), (at[3 * row[:, None] + np.arange(3)].ravel(), np.repeat(np.arange(len(row)), 3))), shape=(model.n, len(row)))        # every point moves along the normal
    turn = -G * (n @ N.T) / np.abs(out)[:, None] * (1 if edge[1] == "1" else -1)
    # what the other supports leave free
    own = sp.csr_matrix((np.ones(s.n), (np.arange(s.n), at)), shape=(s.n, model.n)) @ V
    B = [c @ own for j, c in enumerate(s._rows) if j != number] + ([c @ V for c in model._rows] if model is not s else [])
    B = sp.vstack([sp.csr_matrix(b) for b in B]).tocsr() if B else sp.csr_matrix((0, len(row)))
    B = B[np.diff(B.indptr) > 0].toarray()
    if len(B):
        _, size, Z = np.linalg.svd(B)
        Z = Z[int(np.sum(size > 1e-9)):].T
        if not Z.shape[1]:
            return None
        V, turn = V @ Z, turn @ Z
    c = np.linalg.lstsq(np.sqrt(w)[:, None] * turn, np.sqrt(w) * M, rcond=1e-10)[0]
    g = turn @ c
    return w @ (g * M), float(r @ (V @ c)), uv, w, g


def _held(model, l, z, d):
    """The same for a support whose rotation is held by its stiffness; None on a line inside a shell, where the moment jumps."""
    s, uv, t = model.shells[l["a"]], np.asarray(l["uv"][0]), np.asarray(l["tangents"], float)
    P = s.patch
    size = np.array([np.ptp(P.U), np.ptp(P.V)])
    step = np.stack([-t[:, 1], t[:, 0]], 1) * size[::-1]        # to the left of the line
    step *= 1e-3 / np.linalg.norm(step / size, axis=1)[:, None]
    k, start = len(uv) // 2, np.array([P.U[0], P.V[0]])
    if s.trimmed and hasattr(s, "_spline"):
        from .cad import _Outline
        inside = _Outline(s._spline)
    else:
        inside = lambda x: np.all((x >= start) & (x <= start + size), 1)
    left, right = inside(np.stack([uv[k] + step[k], uv[k] - step[k]]))
    if left == right:
        return None
    M = _across(s, d[model._places(l["a"])], uv, t)[0]
    w, m = np.asarray(z["length"]).ravel(), np.asarray(z["moment"]).ravel() * (-1 if left else 1)
    return w @ M**2, float(w @ (M * m)), uv, w, M


def support_moments(result):
    """Error of the moments that are read on clamped edges, from a comparison with the reactions of the clamps.

    Parameters
    ----------
    result : structiga.analyses.Static
        Result of ``static()``.

    Returns
    -------
    list of dict
        One for each edge that ``clamp`` holds, or whose rotation another support holds: ``shell``, its number; ``edge``, its name, or None for a support along a curve; ``uv``, places on the edge, shape (m, 2); ``error``, what has to be added to the moments there, relative to them, in the mean weighted by the
        moments, so that ``(1 + error) * M`` is a better value; ``share``, the same relative to the moment that would strain the section as much as the most strained place of the model; ``size``, the moment of the edge in this measure. Edges without a moment, and those at which other supports leave no free turn, are left out,
        and so are those where a moment is applied or handed over by a joint on the same line, since the reaction contains it.

    See Also
    --------
    structiga.refinement.estimate : Solves on a finer mesh, for any result.

    Examples
    --------
    The moment in the middle of a clamped edge of a square plate under pressure is 0.0513 p a^2:

    >>> import structiga as si
    >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(1, 0, 0), (1, 1, 0)]], degree=1).refine(degree=3, elements=8), si.isotropic(70e9, 0.3, 0.01))
    >>> plate.clamp(["u0", "u1", "v0", "v1"])
    >>> plate.add_pressure(1e3)
    >>> result = plate.static()
    >>> M = abs(plate.resultants(result.d, (0, 0.5))[1][0, 0])
    >>> error = si.checks.support_moments(result)[0]["error"]
    >>> print(round(M, 1), round(M * (1 + error), 1))
    48.7 51.5
    """
    return _edges(result.shell, result.d, result.K @ np.asarray(result.d) - result.f)


def _shared(model, i, uv, work, d):
    """Whether the reaction at a held line of the shell i holds more than the moment of this shell: a moment that is applied there, or that a joint on the same line hands over."""
    from .patch import EDGES
    s = model.shells[i]
    P = s.patch
    line = P.evaluate(uv[np.lexsort(uv.T)])
    near = 1e-4 * np.linalg.norm(np.ptp(P.P.reshape(-1, 3), 0)) + 1.01 * np.linalg.norm(np.diff(line, axis=0), axis=1).max(initial=0)

    def on(x):
        """Points on the line, of which the two nearest known points span a chord."""
        o = np.linalg.norm(x[:, None] - line, axis=2)
        k = np.argsort(o, axis=1)[:, :2]
        a, b = line[k[:, 0]], line[k[:, 1]]
        off = np.linalg.norm(np.cross(b - a, x - a), axis=1) / np.linalg.norm(b - a, axis=1)
        return (o.min(1) < near) & (off < 0.02 * near + 1e-4 * np.linalg.norm(np.ptp(line, axis=0)))
    for kind, where, par, *_ in s._all_of("_loads"):
        if kind == "moment" and np.any(par) and isinstance(where, str) and where in EDGES and on(P.evaluate(P._edge_points(where))).all():
            return True
    if model is s:
        return False
    if any(kind == "moment" and np.any(par) and on(model.shells[c.patch].patch.evaluate(np.asarray(c.uv))).all() for c, _, kind, par in model._all_of("_curves")):
        return True
    if not model.joints:
        return False
    x = model.joint_results(d)
    here = on(x["x"])
    return abs(np.sum((x["moment"] * x["length"])[here])) > 0.01 * abs(work)


def _edges(model, d, r, least=0.0, top=None):
    """Rows of :func:`support_moments`. least: those with a smaller share are left out before the joints are asked, which takes the most time; top: twice the largest density of the strain energy, if it is known."""
    from .supports import Tilt
    d = d.view(type(d))                                         # without the mark that would lead here again
    found = [(i, t.edge, _clamped(model, i, j, t, d, r)) for i, s in enumerate(model.shells) for j, t in s._tilts if isinstance(t, Tilt)]
    links = [l for l in getattr(model, "_links", ()) if l["b"] is None]
    if any(l["rotation"] for l in links):
        found += [(l["a"], None, _held(model, l, z, d)) for l, z in zip(links, model._support_states(d, 1.0, lambda l: l["rotation"])) if l["rotation"]]
    if top is None:
        top = max(float(_recovered(s, d[model._places(i)], True)[1].max()) for i, s in enumerate(model.shells)) if found else 0.0
    out = []
    for i, edge, x in found:
        if x is None:
            continue
        read, true, uv, w, g = x
        s = model.shells[i]
        c = np.mean(s._laws[0].C, 0) if s._varies else np.asarray(s.section.C)[:6, :6]
        D, turn = 1 / np.linalg.inv(c)[3:5, 3:5].diagonal().max(), np.sqrt(w @ g**2 * w.sum())
        if not turn > 0:
            continue
        M = abs(true) / turn
        most = np.sqrt(max(D * top, M**2))
        if not M > 1e-6 * most:                                 # nothing but rounding
            continue
        if abs(true - read) / turn <= least * most or _shared(model, i, uv, true / turn * w.sum(), d):
            continue
        out.append(dict(shell=i, edge=edge, uv=uv, error=float((true - read) / read) if read else np.inf, share=float((true - read) / turn / most), size=float(M / most)))
    return out


def _told(rows, what, level):
    x = max(rows, key=lambda x: abs(x["share"]))
    where = f"the edge {x['edge']} of shell {x['shell']}" if x["edge"] else f"a support of shell {x['shell']}"
    warnings.warn(f"{what} {where}, where it is held against rotation, are too {'small' if x['error'] > 0 else 'large'} by about {100 * abs(x['error']):.0f} %, from a comparison with the reaction of the support. Use smaller elements there, as model.refined('supports', distance=..., levels=1), or degree 4; "
                  "checks.support_moments(result) gives the errors of all such edges", AccuracyWarning, stacklevel=level)


def read(model, d, shell, uv, level=4):
    """Warn if moments or stresses are read on a clamped edge where they are wrong by more than 3 %, see :func:`support_moments`.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : numpy.ndarray
        Displacements. Only ``static().d`` itself brings the reactions; for all others nothing is done.
    shell : int
        Number of the shell.
    uv : numpy.ndarray
        Parameters of the places, shape (m, 2).
    level : int, optional
        `stacklevel` of the warning. 4 by default.

    Warns
    -----
    AccuracyWarning
        Once for each model.
    """
    r = getattr(d, "_reactions", None)
    if r is None or model.n > LARGE or not _wanted():
        return
    s = model.shells[shell]
    P, uv = s.patch, np.atleast_2d(np.asarray(uv, float))
    size = np.array([np.ptp(P.U), np.ptp(P.V)])
    lines = [(np.abs(uv[:, t.k] - (P.U, P.V)[t.k][-1 if t.edge[1] == "1" else 0]) < 1e-6 * size[t.k]).any() for _, t in s._tilts if hasattr(t, "edge") and hasattr(t, "k")]
    for l in getattr(model, "_links", ()):
        if l["b"] is None and l["rotation"] and l["a"] == shell:
            q = np.asarray(l["uv"][0]) / size
            gap = np.linalg.norm(uv[:, None] / size - q, axis=2)
            t = np.asarray(l["tangents"])[gap.argmin(1)] / size
            e = uv / size - q[gap.argmin(1)]
            reach = np.linalg.norm(np.diff(q, axis=0), axis=1).max(initial=0)
            lines.append(((np.abs(e[:, 0] * t[:, 1] - e[:, 1] * t[:, 0]) < 1e-4 * np.linalg.norm(t, axis=1)) & (gap.min(1) <= reach)).any())
    if not any(lines):
        return
    if not hasattr(d, "_errors"):
        if _seen.knows(_design(model), "edge"):
            return
        d._errors = _edges(model, d, r)
    rows = [x for x in d._errors if x["shell"] == shell and abs(x["share"]) > EDGE]
    if rows and not _seen.knows(design := _design(model), "edge"):
        _seen.add(design, "edge")
        _told(rows, "the moments and bending stresses at", level)


def _halves(model):
    """The model with halved elements. Whole patches get knot lines: the same functions as those of a local refinement, in a third of the time."""
    from .hierarchy import LocalPatch
    from .refinement import divided, rebuilt
    if any(isinstance(s.patch, LocalPatch) for s in model.shells):
        return rebuilt(model, [s._divided(np.arange(len(s.patch.boxes))) for s in model.shells])
    return divided(model, (2, 2), None)


def mesh_error(result):
    """How much the displacements of a static solution change with halved elements.

    This shows an error that no look at one solution can show, for the price of a model with about four times the unknowns. ``foundation_error`` is another name for it.

    Parameters
    ----------
    result : structiga.analyses.Static
        Result of ``static()``.

    Returns
    -------
    tuple
        The largest change of a displacement relative to the largest displacement, about the error of the mesh; and the point (x, y, z) where it is.

    Raises
    ------
    ValueError
        If the model cannot be repeated on a finer mesh.

    See Also
    --------
    structiga.refinement.estimate : The error of one result, for any analysis that is linear.

    Examples
    --------
    A force on a plate that lies on a bed. The dimple has the size (4 D / k)^(1/4) = 0.13, the elements 0.25:

    >>> import structiga as si
    >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, 0)]], degree=1).refine(degree=3, elements=(8, 4)), si.isotropic(70e9, 0.3, 0.01))
    >>> plate.fix(["u0", "u1", "v0", "v1"], "xy")
    >>> plate.add_foundation(1e8)
    >>> plate.add_point_force((1.03, 0.47, 0), (0, 0, -500))
    >>> with si.checks.quiet():
    ...     error, place = si.checks.mesh_error(plate.static())
    >>> error > 0.1
    True
    """
    from .refinement import transfer
    model = result.shell
    fine = _halves(model)
    d = np.asarray(type(result)(fine).d)
    change = d - transfer(model, fine) @ np.asarray(result.d)
    size, worst, place = 0.0, -1.0, None
    for i, s in enumerate(fine.shells):
        uv, at = s.points[0], fine._places(i)
        x = s.patch._net_at(uv, np.concatenate([s._net(y[at]).reshape(-1, 3) for y in (d, change)], 1), 1)[0]
        u, x = np.linalg.norm(x[:, :3], axis=1), np.linalg.norm(x[:, 3:], axis=1)
        size = max(size, float(u.max()))
        if x.max() > worst:
            worst, place = float(x.max()), tuple(s.patch.evaluate(uv[[x.argmax()]])[0].tolist())
    return worst / max(size, 1e-300), place


foundation_error = mesh_error                                   # its name for results on a foundation


def _singular(model):
    """Places in space where forces and moments may have no limit: corners, point forces and springs, ends of joints and of supports along curves."""
    from .strength import _Zone
    z = object.__new__(_Zone)
    z.model, z.of = model, []
    z._corners(), z._forces()
    X = [model.shells[i].patch.evaluate(uv) for i, uv, _, _ in z.of]
    X += [model.shells[l["a"]].patch.evaluate(np.asarray(l["uv"][0])[slice(None) if l["single"] else [0, -1]]) for l in model._links]
    return np.concatenate(X)


class _Fields:
    """Displacements, membrane forces and moments of states of a model at the quadrature points, for comparisons with other meshes, see the notes of this module."""

    def __init__(self, model):
        self.at, self.inverse, near = [s.points[0] for s in model.shells], [], cKDTree(_singular(model))
        area, X, free = [], [], []
        for s, uv in zip(model.shells, self.at):
            C = np.asarray(s._laws[0].C if s._varies else s.section.C)
            self.inverse.append(np.linalg.inv(C[..., :6, :6]))
            A = s.patch._net_at(uv, s.patch.P.reshape(-1, 3), 3)
            area.append(s.points[1] * np.linalg.norm(np.cross(A[1], A[2]), axis=1)), X.append(A[0])
            free.append(near.query(A[0])[0] > _radii(s.patch)[s.patch.element_at(uv)])
        self.area, self.X, self.free = map(np.concatenate, (area, X, free))
        self.first = np.cumsum([0] + [len(uv) for uv in self.at])

    def of(self, model, d):
        """Displacements (m, 3) and forces and moments (m, 6)."""
        r = []
        for i, (s, uv) in enumerate(zip(model.shells, self.at)):
            q = np.asarray(d)[model._places(i)]
            r.append(np.concatenate([s.patch._net_at(uv, s._net(q).reshape(-1, 3), 1)[0], *s._forces(q, uv, True, 1.0)], 1))
        return np.concatenate(r)

    def _most(self, x, share):
        """The value that x passes on this share of the area."""
        k = np.argsort(-x)
        a = np.cumsum(self.area[k])
        return float(x[k[min(np.searchsorted(a, share * a[-1]), len(k) - 1)]]) if len(k) else 0.0

    def change(self, a, b):
        """From the state a to b: the largest change of a displacement relative to the largest one, with its place, and that of the forces or moments, with the place and the name."""
        size, u = np.linalg.norm(b[:, :3], axis=1).max(), np.linalg.norm((a - b)[:, :3], axis=1)
        strain, part = 0.0, []
        for name, k in (("forces N", slice(0, 3)), ("moments M", slice(3, 6))):
            norm = lambda x: np.concatenate([np.sqrt(np.maximum(np.einsum("mi,...ij,mj->m", y, C[..., k, k], y), 0)) for y, C in ((x[i:j, 3:][:, k], C) for i, j, C in zip(self.first[:-1], self.first[1:], self.inverse))])
            part.append((self._most(norm(b), PEAK), norm(a - b), name))
            if k.start == 0:
                strain = max(np.abs(np.einsum("...ij,mj->mi", C[..., k, k], b[i:j, 3:6])).max(initial=0) for i, j, C in zip(self.first[:-1], self.first[1:], self.inverse))
        size = max(size, 1e-9 * strain * np.linalg.norm(np.ptp(self.X, 0)), 1e-300)        # a heated plate between rigid walls: its displacements are rounding
        worst, top = (0.0, None, ""), max(t for t, _, _ in part)
        for t, x, name in part:
            if t > PART * top and self.free.any():              # forces of a plate in bending are rounding
                e = self._most(np.where(self.free, x, 0), AREA) / t
                if e > worst[0]:
                    worst = e, tuple(self.X[np.argmax(np.where(self.free, x, 0))].tolist()), name
        return float(u.max() / size), tuple(self.X[u.argmax()].tolist()), worst


def _radii(patch):
    from .refinement import _extent
    return _extent(patch)[1]


def _wide(shell):
    """Whether every hole of a cut shell is wider than two of its elements: a smaller one hides from meshes of larger elements as well."""
    if not shell.trimmed:
        return True
    if getattr(shell, "_spline", None) is None:
        return False
    B, loops = shell.patch.boxes, {}
    size = (B[:, 2:] - B[:, :2]).max(0)
    for c in shell._spline.outline:
        if not c.slit:
            loops.setdefault(c.loop, []).append(c.point_at(np.linspace(0, 1, 9))[0])
    return all(np.all(np.ptp(np.concatenate(uv), axis=0) > 2 * size) for uv in loops.values())


def _doubled(result):
    """The static solution with the functions of a mesh of elements twice as large, or None if there is no such mesh. These are combinations of the functions of the model: nothing is assembled, and joints, loads and supports stay.
    Along a direction with one element they are the polynomials of one degree less."""
    from .hierarchy import LocalPatch
    from .supports import reduce
    model = result.shell
    if any(isinstance(s.patch, LocalPatch) or not _wide(s) for s in model.shells):
        return None
    blocks, shear = [], []
    for s in model.shells:
        P, r = s.patch, []
        for U, p in ((P.U, P.p), (P.V, P.q)):
            x, m = np.unique(U, return_counts=True)
            single = 1 + np.flatnonzero(m[1:-1] == 1)
            if len(x) == 2:
                q, V = p - 1, np.repeat(x, m - 1)
            elif len(single):
                m[single[::2]] = 0
                q, V = p, np.repeat(x, m)
            else:
                return None
            i, j, v = _core.refine(V, q, U, p)
            r.append(sp.csr_matrix((v, (i, j)), shape=(len(U) - p - 1, len(V) - q - 1)))
        C = sp.diags(1 / P.w.ravel()) @ sp.kron(*r)
        blocks.append(sp.kron(C, sp.identity(3)))
        if s.theory == "shear":
            shear.append(sp.kron(C, sp.identity(2)))
    T = sp.block_diag(blocks + shear, format="csr")
    rows, values = model._constraints()
    m = len(rows) - len(model._extensions(rows))                # those of cut shells tie functions across a hole, and would hold the larger ones around it
    Z, d0 = reduce(sp.vstack(rows[:m]) @ T, np.concatenate(values[:m]), T.shape[1]) if m else (sp.identity(T.shape[1], format="csr"), np.zeros(T.shape[1]))
    return _solution(sp.csr_matrix(T @ Z), T @ d0, result.K, result.f)


def _solution(Z, d0, K, f):
    """Displacements Z q + d0 without a look at the rounding, which is far below the changes that are looked for."""
    A = reduced(Z, K)
    size = A.diagonal()
    use = np.flatnonzero(size > 1e-13 * size.max(initial=0.0))  # functions that a cut shell hardly touches
    if len(use) < len(size):
        A, Z = A[use][:, use], Z[:, use]
    return Z @ Factor(A, pivoting=False).once(Z.T @ (f - K @ d0)) + d0


def _static_change(result):
    """The changes of :meth:`_Fields.change` with halved elements; None if they are small for certain."""
    model = result.shell
    fields = _Fields(model)
    here = fields.of(model, result.d)
    try:
        d = _doubled(result)
    except (ValueError, RuntimeError):                          # supports with values that larger elements cannot follow
        d = None
    if d is not None:
        u, _, force = fields.change(fields.of(model, d), here)
        if u < HALF / 2 and force[0] < 1.2 * FORCE:             # the error falls with each halving, and so does the change
            return None
    fine = _halves(model)
    Z, d0 = fine.reduction
    return fields.change(here, fields.of(fine, _solution(Z, d0, fine.calc_K0(), fine.calc_fext() + fine._held_force())))


def _finer(result, what):
    """Largest change of a result with halved elements, relative to its limit, and in words what changes; None if there is no such model."""
    from .analyses import Nonlinear, Static
    model, state = result.shell, getattr(result, "state", None)
    if model._contacts or isinstance(state, Nonlinear):
        return None
    try:
        with quiet():
            if what in ("static", "nonlinear"):
                x = _static_change(result if what == "static" else Static(model))
                if x is None:
                    return 0.0, ""
                x, place, (force, near, name) = x
                if what == "static" and force > FORCE and not x > HALF:
                    return force / FORCE, f"the {name} near ({', '.join(f'{c:.4g}' for c in near)}) change by {100 * force:.0f} % of the largest ones, though the displacements are right to about {max(100 * x, 0.1):.1g} %"
                return x / HALF, f"{'' if what == 'static' else 'in the linear solution '}the displacement near ({', '.join(f'{c:.4g}' for c in place)}) changes by {100 * x:.0f} % of the largest one"
            fine = _halves(model)
            k = len(result.values)
            if what == "buckling":
                pair = [np.sort(r.values[r.values > 0]) for r in (result, type(result)(fine, k, result._with))]
            else:
                pair = [r.values[r.values > r._zero] for r in (result, type(result)(fine, k, result.rotary, None if state is None else type(state)(fine)))]
            k = min(map(len, pair))
            if not k:
                return None
            x = np.abs(pair[1][:k] / pair[0][:k] - 1)
            i = int(np.argmax(x > HALF)) if np.any(x > HALF) else 0
            return x[i] / HALF, f"the {'load factor' if what == 'buckling' else 'frequency'} number {i + 1} changes by {100 * x[i]:.0f} %"
    except (ValueError, RuntimeError):                          # supports or loads by numbers of unknowns, a second analysis that fails
        return None


def _outside():
    """`stacklevel` of the first caller outside of this package."""
    here, n, f = os.path.dirname(os.path.abspath(__file__)) + os.sep, 1, sys._getframe(1)
    while f.f_back is not None and os.path.abspath(f.f_code.co_filename).startswith(here):
        f, n = f.f_back, n + 1
    return n


def bent(model, d, modes, squares):
    """Warn if a linear state bends the shell too much to vibrate about it, see the notes of this module.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    d : array_like
        Displacements of the linear state, shape (n,).
    modes : numpy.ndarray
        Modes about the state in the columns, with ``phi' M phi = 1``.
    squares : array_like
        Squares of their angular frequencies.

    Returns
    -------
    float
        The largest share of the missing stiffness in that of a mode.

    Warns
    -----
    AccuracyWarning
        Once for each model.
    """
    d, V, w = np.asarray(d, float), np.asarray(modes), np.asarray(squares)
    use = w > 1e-8 * np.max(w, initial=0.0)                     # not the rigid motions
    if not _wanted() or not use.any() or model._contacts or _seen.knows(design := _design(model), "bent"):
        return 0.0
    Q = model.calc_KT(d) - model.calc_K0() - model.calc_KG(d)
    x = float(np.max(np.abs(np.sum(V[:, use] * (Q @ V[:, use]), 0)) / w[use]))
    if x > BENT:
        _seen.add(design, "bent")
        warnings.warn(f"the shell bends too much in the state of static() to vibrate about it: the stiffness that a linear state leaves out is {100 * x:.0f} % of that of a mode, so the frequencies can be wrong by about as much, mostly too low. Take the state of a nonlinear path, state=model.nonlinear()", AccuracyWarning, stacklevel=_outside())
    return x


def _on_bed(result, what, level, design):
    """Compare a result on a foundation with that of halved elements, see the notes of this module."""
    model = result.shell
    if model.n > FINE or model._contacts or _seen.knows(design, "bed", what):
        return
    k = np.concatenate([np.concatenate([x for x, _ in b.at]) for _, b in model._all_beds()])
    pattern = "bed", what, hash(np.round(np.log2(np.maximum(k / k.max(), 1e-6))).tobytes())
    if _seen.knows(design, *pattern):
        return
    _seen.add(design, *pattern)
    from . import refinement
    from .analyses import Static
    try:
        with quiet():
            if what in ("static", "nonlinear"):
                x, place = foundation_error(result if what == "static" else Static(model))
                text = f"{'' if what == 'static' else 'in the linear solution '}a displacement near ({', '.join(f'{c:.4g}' for c in place)}) changes by {100 * x:.0f} % of the largest one"
            else:
                first = 0 if what == "buckling" else int(np.argmax(result.values > result._zero))       # not a rigid motion along the bed
                e = refinement.estimate(model, refinement.BucklingLoad() if what == "buckling" else refinement.Frequency(first), result)
                x = abs(e.error / e.value)
                text = f"the first {'load factor' if what == 'buckling' else 'frequency'} changes by {100 * x:.0f} %"
    except (ValueError, RuntimeError):                          # supports or loads by numbers of unknowns: there is no finer mesh
        return
    if x > BED:
        _seen.add(design, "bed", what)
        warnings.warn(f"the mesh is coarse for the elastic foundation: with halved elements {text}. A foundation is felt over the length (4 D / k)^(1/4), and elements where the displacements change, "
                      "as beside loads, edges and lifted parts and in the waves of buckling, must not be much larger. Use smaller elements there, and check with checks.mesh_error(static) or refinement.estimate(model, goal)", AccuracyWarning, stacklevel=level + 1)


def look(result, what, d, linear=True, level=3):
    """Warn if the mesh is coarse for a result, or a soft support matters.

    Parameters
    ----------
    result : object
        Result of an analysis with the member `shell`; it is returned.
    what : str
        ``"static"``, ``"buckling"``, ``"frequencies"``, ``"nonlinear"`` or ``"strength"``.
    d : numpy.ndarray
        Displacements, or the first mode.
    linear : bool, optional
        Take the linear strains. True by default.
    level : int, optional
        `stacklevel` of the warnings. 3 by default.

    Returns
    -------
    object
        The result.

    Warns
    -----
    AccuracyWarning
        Once for each kind of result and model.
    """
    model = result.shell
    if not _wanted() or not np.any(d):
        return result
    design = _design(model, what != "frequencies" or getattr(result, "state", None) is not None)
    if what != "strength" and any(s._soft_edges for s in model.shells) and not _seen.knows(support := _design(model, False), "soft"):
        x = softness(model, d, d @ (model.calc_K0() @ d))
        if x > SOFT:
            _seen.add(support, "soft")
            warnings.warn(f"the edges held with fix(...) are soft supports, on which the director can turn along the edge: about {100 * x:.0f} % softer here than the hard supports of handbooks and of the thin theory. Say which one is meant: fix(edge, 'z', hard=True) or hard=False", AccuracyWarning, stacklevel=level)
    if what != "strength" and model._bedded:
        _on_bed(result, what, level, design)
    if what in ("buckling", "nonlinear"):
        crimped(result, what, level + 1)
    if model.n > LARGE or _seen.knows(design, what):
        return result
    _seen.add(design, what)
    whole, peak, _, top = _rough(model, d, linear)
    if what == "strength":
        if peak > STRESS:
            warnings.warn(f"the largest stresses change by about {100 * peak:.0f} % from one element to the next: the true ones may be much higher. Use smaller elements there, as model.refined('holes', distance=..., levels=2), and check with refinement.estimate(model, StrengthBound(criterion)). "
                          "At re-entrant corners, ends of joints and point forces they have no limit: leave these out with criterion.away_from(...)", AccuracyWarning, stacklevel=level)
            return result
        if getattr(d, "_reactions", None) is not None:
            rows = [x for x in _edges(model, d, d._reactions) if abs(x["share"]) > EDGE and x["size"] > 0.5]
            if rows:
                _told(rows, "the strength may be judged by stresses that are wrong: the moments at", level + 1)
                return result
        edge, inside = result.strength.at_edges(), result.strength.index
        if edge["index"] > (1 + RIM) * inside:
            place = ", ".join(f"{c:.4g}" for c in edge["X"])
            warnings.warn(f"the largest index is {edge['index']:.4g} at ({place}), a corner of an element or the rim of a cutout, {100 * (edge['index'] / inside - 1):.0f} % above `index`, which looks at points inside the elements as `bound` does: the reserve factor is {edge['reserve_factor']:.4g} there, see at_edges(). "
                          "Use smaller elements at this place. At corners of supports, ends of joints and point forces the stresses have no limit: leave these out with criterion.away_from(...)", AccuracyWarning, stacklevel=level)
        return result
    if whole > MESH:
        number = {"static": "work of the loads is too small", "buckling": "load factor is too large", "frequencies": "square of the frequency is too large", "nonlinear": "strain energy is wrong"}[what]
        warnings.warn(f"the mesh is coarse for this result: the {number} by about {100 * whole:.0f} % or, on a very coarse mesh, much more. Use smaller elements or degree 4, and check with refinement.estimate(model, goal)", AccuracyWarning, stacklevel=level)
        return result
    if what in ("buckling", "frequencies"):
        k = np.flatnonzero(result.values > 1e-4 * np.max(result.values, initial=0.0))      # not a rigid motion; the first one is that of above
        x = [(roughness(model, result.modes[:, i])[0], i) for i in _some(k[1:], model)]
        if x and max(x)[0] > MESH:
            x, i = max(x)
            warnings.warn(f"the mesh is coarse for the higher ones of these results: the {'load factor' if what == 'buckling' else 'square of the frequency'} number {i + 1} is too large by about {100 * x:.0f} % or, on a very coarse mesh, much more. The first one shows no such sign, which is no proof. "
                          "Use smaller elements or degree 4 if it matters, and check with refinement.estimate(model, goal)", AccuracyWarning, stacklevel=level)
            return result
    # smooth strains are no proof: inside of one element they are always smooth
    layer = lambda: _edges(model, d, d._reactions, LAYER, top) if what == "static" and getattr(d, "_reactions", None) is not None else []
    few, rows = model.n <= SMALL, None
    if not few:
        rows = layer()
        few = model.n <= FINE and (rows or sum(len(s.patch.boxes) for s in model.shells) <= 4 * len(model.shells))
    if few and _seldom[0]:                                      # the result that is built on this one is compared; this one is looked at when it is asked for
        _seen.drop(design, what)
        return result
    change = _finer(result, what) if few and not model._bedded else None
    if change is None or change[0] > 1:
        rows = layer() if rows is None else rows
        if rows:
            x = max(rows, key=lambda x: abs(x["share"]))
            where = f"the edge {x['edge']} of shell {x['shell']}" if x["edge"] else f"a support of shell {x['shell']}"
            warnings.warn(f"the elements are too large for the bending beside {where}, where it is held against rotation: the moment there is wrong by about {100 * abs(x['error']):.0f} %, and displacements and forces can be wrong by several percent or much more, in curved shells also far from it. "
                          "Use smaller elements there, as model.refined('supports', distance=..., levels=2): in a curved shell of the radius R and the thickness h the layer is about sqrt(R h) wide", AccuracyWarning, stacklevel=level)
        elif change:
            warnings.warn(f"the mesh is coarse for this result: with halved elements {change[1]}, and the error can be larger. The strains are smooth all the same, as always in shells with few elements. Use smaller elements or degree 4 until this change is small; "
                          "checks.mesh_error(static) gives it for displacements, refinement.estimate(model, goal) for other results", AccuracyWarning, stacklevel=level)
    return result


def crimped(result, what, level=3):
    """Warn if short waves, which no ordinary mesh shows, buckle a shell with transverse shear below a result, see :func:`crimping`.

    Parameters
    ----------
    result : object
        Result of ``buckling`` or ``nonlinear``; it is returned.
    what : str
        ``"buckling"`` or ``"nonlinear"``.
    level : int, optional
        `stacklevel` of the warning. 3 by default.

    Returns
    -------
    object
        The result.
    """
    model = result.shell
    if not _wanted() or not any(s.theory == "shear" for s in model.shells) or what == "buckling" and not np.any(result.values > 0) or _seen.knows(design := _design(model), "crimping", what):
        return result
    x = crimping(result)
    first = float(result.values[result.values > 0].min()) if what == "buckling" else np.inf
    if x is not None and first > 1.001 * x["factor"]:           # at every design: the mesh may stay while the core changes
        _seen.add(design, "crimping", what)
        place = ", ".join(f"{c:.4g}" for c in x["x"])
        start = f"the lowest load factor {first:.4g} is not the lowest one" if what == "buckling" else "the shell does not carry the loads of this path up to its end"
        warnings.warn(f"{start}: waves too short for these elements buckle the shell {x['shell']} at {x['factor']:.4g} or below by its transverse shear, near ({place}). This shear crimping of soft cores falls out of every mesh "
                      "that is coarser than the waves: take checks.crimping(result)['factor'] as the limit", AccuracyWarning, stacklevel=level)
    return result


def crimping(result):
    r"""Load factor at which a shell with transverse shear buckles in waves of vanishing length, an upper bound of the lowest one.

    Parameters
    ----------
    result : structiga.analyses.Buckling, structiga.postbuckling.StateBuckling or structiga.analyses.Nonlinear
        Result of ``buckling()``, also with ``state=``, or a path of ``nonlinear()``.

    Returns
    -------
    dict or None
        ``factor``, the bound; ``shell`` and ``x``, the number of the shell and the place where the waves start. None without ``theory="shear"`` and without compression. For a path the load factor at which its forces reach the limit for the first time, between two steps in proportion; None if they do not.

    Notes
    -----
    A short wave of the deflection w in the direction n, in which the director stands still, has the energy :math:`(S_{nn} + \lambda N_{nn})\, w_{,n}^2 / 2` per area, with the shear stiffness S of the section and the membrane force N for the factor 1. The bending stiffness has no part in it. So the lowest load
    factor cannot be above

    .. math::

        \lambda = \min_{x, n} \frac{S_{nn}}{-N_{nn}} .

    In sandwiches with a soft core this shear crimping can come first. A mesh does not show it before its elements are as small as the waves; until then its load factors fall slowly with every finer mesh, and nothing in the smooth modes gives this away. Forces beside corners and single loads have no limit, so the
    value is the one that is reached on an area of :math:`(2 h)^2`, with :math:`h^2 = 12 D_{11} / A_{11}`, the square of the thickness of a plate: a shorter wave is none of a shell.

    Examples
    --------
    >>> import structiga as si
    >>> face, core = dict(E1=70e9, E2=70e9, nu12=0.3, G12=27e9, G13=27e9, G23=27e9), dict(E1=1e6, E2=1e6, nu12=0.3, G12=4e5, G13=2e7, G23=2e7)
    >>> sandwich = si.Laminate([si.Ply(h=0.001, **face), si.Ply(h=0.02, **core), si.Ply(h=0.001, **face)])
    >>> plate = si.Patch([[(0, 0, 0), (0, 0.2, 0)], [(1, 0, 0), (1, 0.2, 0)]], degree=1).refine(3, (24, 6))
    >>> strip = si.Shell(plate, sandwich, theory="shear")
    >>> strip.fix(["u0", "u1", "v0", "v1"], "z", hard=True), strip.fix("u0", "x"), strip.fix("u0v0", "y")
    (None, None, None)
    >>> strip.add_edge_force("u1", (-1e5, 0, 0))
    >>> print(round(si.checks.crimping(strip.buckling(1))["factor"] / (sandwich.shear[0, 0] / 1e5), 6))
    1.0
    """
    from .analyses import Nonlinear
    model = result.shell
    if hasattr(result, "_grow"):                                # linear buckling
        d0, d1 = (np.zeros(model.n) if x is None else np.array(x.d) for x in (result._steady, result._grow))
        return _crimps(model, lambda s, at, uv: (s._forces(d0[at], uv, True, 0.0)[0], s._forces((d0 + d1)[at], uv, True, 1.0)[0]))
    if isinstance(result, Nonlinear):                           # the first step at which short waves need no more load
        last, before = None, 0.0
        for i, l in enumerate(result.load_factors):
            d = np.array(result.d[i])
            x = _crimps(model, lambda s, at, uv: (0.0, s._forces(d[at], uv, False, float(l))[0]))
            now = 0.0 if x is None else 1 / x["factor"]
            if now >= 1:                                        # between two steps in proportion
                start = float(result.load_factors[i - 1]) if i else 0.0
                return dict(x, factor=start + (float(l) - start) * (1 - before) / (now - before))
            last, before = x, now
        return None
    d, l = np.array(result.d), result.load_factor               # a loaded state and its rate; the strains are quadratic, so a central difference is exact
    e = 1e-3 * np.abs(d).max() / max(np.abs(result.rate).max(), 1e-300) or 1e-3

    def forces(s, at, uv):
        a, b, c = (s._forces((d + x * result.rate)[at], uv, False, l + x)[0] for x in (-e, 0.0, e))
        return b, b + (c - a) / (2 * e)
    x = _crimps(model, forces)
    return x and dict(x, factor=l + x["factor"])


def _crimps(model, forces):
    """Smallest factor at which the membrane forces, given by a function as those for the factors 0 and 1 between which they are linear, take the shear stiffness away on the smallest area that counts; its shell and place. None if there is none."""
    best = None
    square = lambda N: N[:, [0, 2, 2, 1]].reshape(-1, 2, 2)
    for i, s in enumerate(model.shells):
        if s.theory != "shear":
            continue
        (uv, w), P = s.points, s.patch
        N0, N1 = forces(s, model._places(i), uv)
        S = np.broadcast_to(np.asarray(s._laws[0].shear if s._varies else s.section.shear, float), (len(uv), 2, 2)) + (square(N0) if np.ndim(N0) else 0.0)
        firm = np.linalg.eigvalsh((S + S.transpose(0, 2, 1)) / 2)[:, 0] > 0             # else the forces for the factor 0 are too large already
        a = np.full(len(uv), np.inf)
        a[firm] = np.linalg.eigvals(np.linalg.solve(S[firm], -square(N1 - N0)[firm])).real.max(axis=1)        # 1 / factor
        R, X = P.functions(uv), P.P.reshape(-1, 3)
        k = np.argsort(-a, kind="stable")
        area = np.cumsum((w * np.linalg.norm(np.cross(R[1] @ X, R[2] @ X), axis=1))[k])
        C = np.mean(s._laws[0].C, 0) if s._varies else np.asarray(s.section.C)
        h = float(np.sqrt(12 * C[3, 3] / C[0, 0]))              # of a plate; about 1.7 times the core of a sandwich
        j = k[min(np.searchsorted(area, 4 * h * h), len(k) - 1)]
        if a[j] > 0 and (best is None or 1 / a[j] < best["factor"]):
            best = dict(factor=float(1 / a[j]), shell=i, x=(R[0][[j]] @ X)[0])
    return best


def _some(k, model, most=6):
    """Some of the numbers k, with the last one: all in small models, where the estimate costs next to nothing."""
    return k if model.n < FINE // 2 or len(k) <= most else k[np.unique(np.linspace(0, len(k) - 1, most).round().astype(int))]


def motion(result, what, states, linear=True, together=False, level=3):
    """Warn if the mesh is coarse for a vibration, by :func:`roughness` of its states.

    Parameters
    ----------
    result : object
        Result of ``harmonic``, ``random`` or ``transient``; it is returned.
    what : str
        Name of the analysis.
    states : numpy.ndarray
        Displacements at frequencies or times, shape (m, n), real or complex.
    linear : bool, optional
        Take the linear strains. True by default.
    together : bool, optional
        Whether the states are parts of one result, whose energies are added, as those of a random vibration. False by default: each one is judged.
    level : int, optional
        `stacklevel` of the warnings. 3 by default.

    Returns
    -------
    object
        The result.

    Warns
    -----
    AccuracyWarning
        Once for each analysis and model.
    """
    model = result.model
    if not _wanted() or model.n > LARGE or not np.any(states) or _seen.knows(design := _design(model), what):
        return result
    _seen.add(design, what)
    x = np.asarray(states)
    if linear:
        energy = np.sum(x.conj() * (model.calc_K0() @ x.T).T, 1).real
        k = np.argsort(-energy)[:6 if together else 3]
    else:                                                       # rotations have no energy that a matrix gives
        k = np.zeros(0, int)
    if not together:                                            # the most strained states, and some of all
        k = np.unique(np.r_[k, np.linspace(0, len(x) - 1, 9).round().astype(int)])
    part = lambda y: np.real(y) if np.linalg.norm(np.real(y)) >= np.linalg.norm(np.imag(y)) else np.imag(y)
    e, _, energy = np.array([_rough(model, np.array(part(x[i])), linear)[:3] for i in k if np.any(x[i])] or np.zeros((1, 3))).T
    k = np.array([i for i in k if np.any(x[i])] or [0])
    if what == "transient":                                     # against the largest energy: the first short waves of a blow matter less than what follows
        e = e * energy / max(energy.max(), 1e-300)
    worst, i = (float(e @ energy / max(energy.sum(), 1e-300)), 0) if together else (float(e.max()), int(k[e.argmax()]))
    if worst > MESH:
        where = {"harmonic": lambda: f" at the angular frequency {result.frequencies[i]:.4g}", "transient": lambda: f" at the time {result.times[i]:.4g}", "random": lambda: ""}[what]()
        warnings.warn(f"the mesh is coarse for this vibration: the waves{where} are too short for the elements, and their strain energy is wrong by about {100 * worst:.0f} %. The frequencies of such waves are too high, so near a resonance the response can be wrong by any factor. "
                      "Use smaller elements or degree 4, and compare with halved ones, model.divided(...)", AccuracyWarning, stacklevel=level)
    return result
