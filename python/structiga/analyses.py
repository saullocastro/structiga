"""Analyses with the solvers of structsolve, their results and the gradients of the results."""
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.sparse.linalg import splu

from . import _core
from ._fixed import pointing
from .section import _few
from .patch import _axis, _place
from . import gradients as gr
from . import condensed
from .condensed import Lost, balance
from .eigen import buckling, fast_solver, frequencies
from .gradients import RepeatedEigenvalueError
from .joints import _held
from .model import LinearState, SmallState, _marked
from .view import Shown
from .measures import smooth_maximum
from .checks import bent, seldom
from .contact import _faces_from, _passed
from .resolution import STATIC, coarse, own_points, pressed, refine, state_errors, tell, worst
from .patch import EDGES
from .sparse import Factor, reduced


METHODS = "NR", "stabilized_NR", "arc_length_riks", "arc_length_crisfield", "displacement_control", "generalized_displacement_control"


def _structsolve():
    try:
        import structsolve
    except ImportError as e:
        raise ImportError("the analyses need structsolve: pip install structsolve") from e
    return structsolve


def _supported(model):
    """Refuse models of which a part can still move as a rigid body.

    Every shell has six rigid motions, in units of its own size. Supports and joints give conditions on them, which must have the full rank."""
    m = len(model.shells)
    cols, X0, L = [], [], []
    for s in model.shells:
        X = s.patch.P.reshape(-1, 3)
        X0.append(X.mean(0))
        L.append(np.ptp(X, 0).max())
        X = (X - X0[-1]) / L[-1]
        R = np.zeros((3 * s.patch.n, 6))                        # the shear variables do not take part
        for k in range(3):
            R[k::3, k] = 1
            R[(k + 1) % 3::3, 3 + k], R[(k + 2) % 3::3, 3 + k] = -X[:, (k + 2) % 3], X[:, (k + 1) % 3]
        cols.append(R)
    rows = model._constraints()[0]
    G = np.zeros((6 * m, 6 * m))
    if rows:
        C = sp.csr_matrix(sp.csc_matrix(sp.vstack(rows))[:, :3 * model._first[-1]] @ sp.block_diag([sp.csr_matrix(c) for c in cols], format="csr"))
        G += (C.T @ C).toarray()
    for l in model._links:
        X, a, r = l["X"], l["a"], l["tangents"]
        c = np.zeros((4 * len(X), 6 * m))
        P = model.shells[a].patch
        F = P.functions(l["uv"][0])
        t = r[:, :1] * (F[1] @ P.P.reshape(-1, 3)) + r[:, 1:] * (F[2] @ P.P.reshape(-1, 3))
        t = t / np.linalg.norm(t, axis=1)[:, None]
        for p, sign in ((a, 1.0),) if l["b"] is None else ((a, 1.0), (l["b"], -1.0)):
            x, q = (X - X0[p]) / L[p], np.zeros((len(X), 3, 6))
            for k in range(3):
                q[:, k, k] = 1
                q[:, (k + 1) % 3, 3 + k], q[:, (k + 2) % 3, 3 + k] = -x[:, (k + 2) % 3], x[:, (k + 1) % 3]
                c[3::4, 6 * p + 3 + k] += l["rotation"] * sign * t[:, k] * min(L[a], L[p] if l["b"] is None else L[l["b"]]) / L[p]
            q = np.einsum("ij,mjk->mik", l["Q"], q)
            for k in range(3):
                c[k::4, 6 * p:6 * p + 6] += sign * q[:, k]
        G += c.T @ c
    for i, b in model._all_beds():
        k = cols[i].T @ (b.K @ cols[i])
        G[6 * i:6 * i + 6, 6 * i:6 * i + 6] += k / k.max()
    e, V = np.linalg.eigh(G)
    free = int(np.sum(e < 1e-13 * max(e[-1], 1e-300)))
    if free:
        raise ValueError(f"the supports {'and joints ' if m > 1 else ''}leave {free} rigid motion{'s' * (free > 1)} free: {_motions(V[:, :free], X0, L)}")


def _motions(free, X0, L):
    """Names of the rigid motions of the whole model in the space of the free ones; X0, L: origin and length of the coordinates of each shell."""
    m, I = len(X0), np.eye(3)
    out = lambda v: v - free @ (free.T @ v)
    move = np.array([np.r_[I[k], 0, 0, 0] for k in range(3)])
    T = np.tile(move, (1, m)).T
    turn = np.array([np.concatenate([np.r_[np.cross(I[k], X0[p]), L[p] * I[k]] for p in range(m)]) for k in range(3)]).T
    names = [f"translation along {c}" for k, c in enumerate("xyz") if np.linalg.norm(out(T[:, k])) < 1e-5 * m**0.5]
    for k, c in enumerate("xyz"):                               # about an axis at any place
        a = np.linalg.lstsq(out(T), out(turn[:, k]), rcond=1e-8)[0]
        if np.linalg.norm(out(turn[:, k] - T @ a)) < 1e-5 * np.linalg.norm(turn[:, k]):
            names.append(f"rotation about {c}")
    if len(names) < free.shape[1]:
        names.append("combined motions of the whole" if m == 1 else "motions of parts against each other, or combined ones")
    return ", ".join(names)


def _tilts(model, pairs):
    """Sum over the pairs (r, v) of the derivative of mu . (C v), with the reactions C' mu = r of the supports: the terms of supports whose coefficients depend on the geometry."""
    ext = model._extensions()
    if not ext and not any(s._tilts for s in model.shells):
        return None
    C = sp.csc_matrix(sp.vstack(model._constraints()[0]))
    solve = _lu(C @ C.T + 1e-9 * abs(C).max()**2 * sp.identity(C.shape[0])).solve      # rows may be redundant
    total = None
    for r, v in pairs:
        mu = np.zeros(C.shape[0])
        for _ in range(4):
            mu += solve(C @ (r - C.T @ mu))
        row = 0 if model.shells[0] is model else sum(c.shape[0] for c in model._rows)
        for i, s in enumerate(model.shells):
            start = np.cumsum([row] + [c.shape[0] for c in s._rows])
            row = start[-1]
            for k, t in s._tilts:
                g = gr._embed(model, i, 0.0, *t.gradient(mu[start[k]:start[k + 1]], v[model._places(i)]))
                total = g if total is None else total + g
        for i, t in ext:
            g = gr._embed(model, i, 0.0, *t.gradient(mu[row:row + t.matrix.shape[0]], v[model._places(i)]))
            row += t.matrix.shape[0]
            total = g if total is None else total + g
    return total



def _lu(A, bordered=False):
    """Factors of a regular matrix, or of one with `bordered` more rows and columns at its end, see :class:`structiga.sparse.Factor`.

    A matrix that is not finite is refused. Newton's method leads to such matrices when it diverges, so the callers must be able to catch this."""
    if np.iscomplexobj(A):
        A = sp.csc_matrix(A)
        if not np.all(np.isfinite(A.data)):
            raise RuntimeError("the matrix of the equations has entries that are not finite: the iteration diverged")
        return splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.01, options=dict(SymmetricMode=True))
    return Factor(A, last=int(bordered), pivoting=bool(bordered))      # pivots help where the leading part is singular but the whole is not; without a border there is no such case, and symmetric factors take half the time


def _derivative_jump(U, q, u):
    """Jump of the derivative of the order q of the functions of the degree q at the simple knot u; without the jump the knot is not there."""
    m = len(U) - q - 1
    at = np.unique(U)
    j = int(np.argmin(np.abs(at - u)))
    d = [BSpline(U, np.eye(m), q).derivative(q)((at[i] + at[i + 1]) / 2) for i in (j - 1, j)]
    return (d[1] - d[0]) / np.abs(d[1] - d[0]).max()


def _kernel(v):
    """Matrix whose columns span the vectors q with v . q = 0."""
    return la.null_space(v[None])


def _count(k):
    if isinstance(k, (str, float)) or np.ndim(k) or k < 1:
        raise ValueError(f"k = {k!r}: a number of eigenvalues, at least 1, is needed")


_AT = {**{n: f"it is computed at a place by the model, model.{m}(result.d, place), with the place (u, v) or (x, y, z)" for n, m in
          dict(displacement="displacement", displacements="displacement", stress="stresses", stresses="stresses", strain="strains", strains="strains", resultants="resultants", moments="resultants", forces="resultants").items()},
       **dict.fromkeys(("u", "x", "q", "solution"), "the vector of all displacements is the member d"), "gradient_of": "see displacement_gradient, compliance_gradient, measure_gradient"}
_EIGEN = {**dict.fromkeys(("frequencies", "omega", "omegas", "load_factors", "load_factor", "loads", "eigenvalues", "factors"), "the numbers are the member values"),
          **dict.fromkeys(("hertz", "hz", "freq", "f"), "the member values has the frequencies in radians per time; divide by 2 pi for Hz"), **dict.fromkeys(("vectors", "eigenvectors", "shapes", "mode"), "the modes are the columns of the member modes")}


class _Factor:
    """Factors of a symmetric positive definite matrix, kept for several right-hand sides, and solutions with iterative refinement."""

    def __init__(self, K):
        self.K, self.size = sp.csr_matrix(K), abs(K).tocsr()
        self.use = np.flatnonzero(self.size.diagonal() > 0)     # unknowns without stiffness stay zero
        A = self.K if len(self.use) == K.shape[0] else self.K[self.use][:, self.use]
        try:                                                    # no pivoting is needed: the ordering for symmetric matrices gives far fewer entries
            self.lu = Factor(A, pivoting=False)
        except RuntimeError as e:
            raise ValueError(f"the linear equations cannot be solved: the stiffness matrix is singular ({e})") from None

    def once(self, b):
        q = np.zeros_like(b, float)
        q[self.use] = self.lu.once(b[self.use])
        return q

    def solve(self, b):
        """Solution and its backward error: refined until it is as small as rounding allows, or no longer falls."""
        def error(q):
            r, s = b - self.K @ q, self.size @ np.abs(q) + np.abs(b)
            return r, float(np.max(np.abs(r[s > 0]) / s[s > 0], initial=0.0)) if np.all(np.isfinite(q)) else np.inf
        q = self.once(b)
        r, e = error(q)
        for _ in range(10):
            if not 1e-15 < e < np.inf:
                break
            new = q + self.once(r)
            r_new, e_new = error(new)
            better, fast = e_new < e, e_new < 0.5 * e
            if better:
                q, r, e = new, r_new, e_new
            if not fast:
                break
        for _ in range(2 if e < 1e-8 else 0):                   # the residual in twice the precision takes the error of the solution, and not only its residual, down to rounding: small differences between two designs then remain
            step = self.once(_core.residual(self.K.indptr, self.K.indices, self.K.data, q, b))
            if not np.abs(step).max() < 1e-3 * np.abs(q).max(initial=0.0):
                break
            q = q + step
            if np.abs(step).max() < 1e-13 * np.abs(q).max():
                break
        return q, e

    def rounding(self, K, Z, d):
        """Changes of the solution d = Z q, in three columns, when all entries of K in the matrix Z' K Z are changed up or down at random by 8 units in the last place, about the rounding of their assembly.
        The entries of Z' K Z would not do: at a pole the large ones of K cancel in it, and the rounding is left."""
        K = sp.csr_matrix(K)
        return Z @ self.once(Z.T @ (8 * np.finfo(float).eps * _core.random_signs(K.indptr, K.indices, K.data, d)))


def _modes(shell, V):
    """Modes for all unknowns. Their sign is free, but an imperfection in the shape of a mode is not the same with the other sign, so it is chosen: the first
    component that is larger than half of the largest one is positive. Equal components of a symmetric mode, whose order is a matter of rounding, do not change this."""
    X = np.asarray(shell.reduction[0] @ V)
    if np.iscomplexobj(X) or not X.size:
        return X
    size = np.abs(X)
    first = np.argmax(size > 0.5 * size.max(0), 0)
    return X * np.where(X[first, np.arange(X.shape[1])] < 0, -1.0, 1.0)


class Static(Shown):
    r"""Linear static solution.

    Parameters
    ----------
    shell : Shell
        Model with loads and supports.

    Attributes
    ----------
    d : numpy.ndarray
        Displacements of the control points, shape (n,).
    f : numpy.ndarray
        External force, shape (n,), with the loads that ``hold_loads`` keeps constant.
    backward_error : float
        Smallest relative change of the single entries of the stiffness and the loads for which the solution would be exact. About 1e-15 is the rounding of the numbers.
    accuracy : float
        Estimated relative error of the displacements by rounding, relative to the largest one. It has nothing to do with the error of the mesh.

    Raises
    ------
    ValueError
        If the supports leave rigid motions free, or the equations were not solved: a backward error above 1e-10 or an accuracy worse than 1e-2.

    Notes
    -----
    The free displacements follow from :math:`Z^T K Z q = Z^T (f - K d_0)`. For a function :math:`J = l \cdot d` the adjoint solution
    :math:`\psi = Z \mu`, :math:`Z^T K Z \mu = Z^T l`, gives

    .. math::

        \frac{\partial J}{\partial P} = \psi^T \left(\frac{\partial f}{\partial P} - \frac{\partial K}{\partial P} d\right).

    The compliance :math:`f \cdot d` without prescribed displacements is its own adjoint. Supports with constant coefficients are kept as they are when the geometry changes. If the
    coefficients depend on the geometry, :math:`C(P)\, d = c`, the terms :math:`-\psi^T C'^T \lambda - \mu^T C' d` are added, with the reactions
    :math:`C^T \lambda = f - K d` and :math:`C^T \mu = l - K \psi`.

    The equations :math:`A q = b` are solved with the factors of :math:`A` and iterative refinement, until the backward error

    .. math::

        \omega = \max_i \frac{|b - A q|_i}{(|A| |q| + |b|)_i}

    stops to fall [1]_. The residual relative to the load is no measure: in a slender structure the terms :math:`|A| |q|` are many times larger than the load that is left of them, so the exact solution, rounded to
    16 digits, has a large residual as well. How much of the solution is lost with the last digit of :math:`K` depends on the structure, not on the solver. The `accuracy` is the change of the displacements
    when all entries of the full matrix :math:`K` are changed at random by 8 units in the last place, the largest of three samples. This covers the differences between models of the same structure in other units of length, and
    the loss at poles, where large terms of :math:`K` cancel. For a cantilever 4 m long with an I section of 50 mm it is 2e-5.

    References
    ----------
    .. [1] M. Arioli, J. W. Demmel and I. S. Duff, "Solving sparse linear systems with sparse backward error", *SIAM Journal on Matrix Analysis and Applications* 10 (1989) 165-190.
       doi:10.1137/0610013
    """

    __getattr__ = pointing(_AT)                      # only for names that do not exist

    def __repr__(self):
        d = np.linalg.norm(self.d[:3 * int(self.shell._first[-1])].reshape(-1, 3), axis=1)
        return f"{type(self).__name__}(largest displacement of a control point {d.max():.6g}, accuracy {self.accuracy:.1g})"

    def __init__(self, shell):
        gr._no_contact(shell, "linear static analysis")
        _supported(shell)
        self.shell = shell
        self.K, self.f = shell.calc_K0(), shell.calc_fext() + shell._held_force()
        Z, d0 = shell.reduction
        self._Kr = reduced(Z, self.K)
        b = Z.T @ (self.f - self.K @ d0)
        self._factor = _Factor(self._Kr)
        q, self.backward_error = self._factor.solve(b)
        self.d = (Z @ q + d0).view(LinearState)
        self.d._reactions = self.K @ np.asarray(self.d) - self.f        # for the check of moments that are read on clamped edges
        m = 3 * shell._first[-1]                                # the displacements, without shear variables
        self.accuracy = float(np.abs(self._factor.rounding(self.K, Z, self.d)[:m]).max() / max(np.abs(self.d[:m]).max(), 1e-300))
        if not (self.backward_error <= 1e-10 and self.accuracy <= 1e-2):
            hint = "; the penalty of the joints may be too large" if shell._links else ""
            raise ValueError(f"the linear equations were not solved: backward error {self.backward_error:.3g}, estimated error of the displacements {self.accuracy:.3g}{hint}")

    @property
    def reactions(self):
        """Forces of the supports.

        Returns
        -------
        numpy.ndarray
            ``K d - f``, shape (n,): the forces that hold control points. Those of springs, ``-k u``, and of the supports along cut edges and at points are not in it: they are parts of ``K d``, and
            ``support_results`` has them. :meth:`support_force` gives the resultant of all.
        """
        return self.K @ self.d - self.f

    def support_force(self, where=None, about=(0.0, 0.0, 0.0)):
        """Total force and moment that the supports give to the shell.

        Parameters
        ----------
        where : callable, optional
            Rule for a part of the supports: it takes places (m, 3) of the undeformed model and gives True or False for each, as ``lambda x: x[:, 0] < 0.5``. All supports by default. The places are the control points and the points of the supports along curves; a clamp also holds the second row of control
            points beside the edge, so let the rule reach some way into the shell.
        about : array_like, optional
            Point (x, y, z) of the moment, the origin by default.

        Returns
        -------
        dict
            ``force`` and ``moment``, three components each: those of ``fix``, ``clamp``, ``symmetry``, springs and supports along curves. With foundations and contacts, whose forces ``foundation_results`` and ``contact_results`` give, they balance the loads.

        Raises
        ------
        ValueError
            If the rule chooses no place, or gives something else than True or False for each.

        Examples
        --------
        >>> import numpy as np, structiga as si
        >>> plate = si.Shell(si.Patch([[(0, 0, 0), (0, 1, 0)], [(2, 0, 0), (2, 1, 0)]], degree=1).refine(degree=3, elements=(6, 3)), si.isotropic(70e9, 0.3, 0.01))
        >>> plate.clamp("u0"), plate.fix("u1", "z")
        (None, None)
        >>> plate.add_pressure(-1000)
        >>> r = plate.static()
        >>> bool(np.isclose(r.support_force()["force"][2], 2000)), bool(np.isclose(r.support_force()["moment"][1], -2000))         # p a b, and p a b times the arm 1 about the axis y
        (True, True)
        >>> left, right = (r.support_force(f)["force"][2] for f in (lambda x: x[:, 0] < 1, lambda x: x[:, 0] > 1))
        >>> print(round(left / 2000, 2), round(right / 2000, 2))                # a beam: 5/8 and 3/8
        0.63 0.37
        """
        return self.shell._support_force(np.asarray(self.reactions), self.d, 1.0, where, about, False)

    @property
    def compliance(self):
        """Work of the loads on the displacements.

        Returns
        -------
        float
            ``f . d``.
        """
        return float(self.f @ self.d)

    def adjoint(self, l):
        """Solution of the reduced equations for another right-hand side.

        Parameters
        ----------
        l : array_like
            Shape (n,).

        Returns
        -------
        numpy.ndarray
            Displacements with zero at the supports, shape (n,).
        """
        Z = self.shell.reduction[0]
        return Z @ self._factor.solve(Z.T @ np.asarray(l, float))[0]

    def _propagate(self, l):
        """Derivative of l . d for a constant vector l."""
        psi = self.adjoint(l)
        g = gr.d_fext(self.shell, psi) - gr.d_KT(self.shell, None, psi, self.d)
        if self.shell._holds:
            g = g + gr.d_fext_held(self.shell, psi)
        t = _tilts(self.shell, [(self.f - self.K @ self.d, psi), (l - self.K @ psi, self.d)])
        return g if t is None else g - t

    def _split(self):
        """The parts of the solution by the constant and by the growing loads."""
        s = self.shell
        if not s._holds:
            return None, self
        f = np.array(s._held_force())
        d = self.adjoint(f)
        return _Part(self, f, d, gr.d_fext_held), _Part(self, self.f - f, self.d - d, gr.d_fext)

    def gradient(self, l):
        """Derivative of a linear function of the displacements.

        Parameters
        ----------
        l : array_like
            Coefficients at the control points, shape (n,), which do not depend on the geometry.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of ``l . d``.
        """
        l = np.asarray(l, float)
        g = self._propagate(l)
        g.value = float(np.dot(l, self.d))
        return g

    def displacement_gradient(self, uv, direction, shell=None):
        """Derivative of the displacement of a point.

        Parameters
        ----------
        uv : tuple of float
            Parameters (u, v) of the point, or its position (x, y, z) in space.
        direction : array_like
            Direction of the displacement, shape (3,), or ``"x"``, ``"y"``, ``"z"``.
        shell : int or str, optional
            Number of the shell of a structure, or the tag of its face. By default the first for parameters (u, v), and for a position the one that is there.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of ``direction . u(uv)``, for a point that keeps its parameters (u, v), or its position (x, y, z), when the design changes, see :meth:`structiga.Shell.locate`. Its `value` is the displacement.
        """
        return _point_gradient(self, uv, direction, self.d, shell)

    def edge_force(self, edge, t, direction, shell=0, gradient=False):
        r"""Force per length that a shell receives through one of its edges from the joints and penalty supports there, recovered from equilibrium.

        Parameters
        ----------
        edge : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``: a whole side of an untrimmed patch without local refinement.
        t : float
            Place on the edge: the parameter that runs along it.
        direction : array_like
            Vector, shape (3,); the result is its product with the force per length.
        shell : int, optional
            Number of the shell in a structure. 0 by default.
        gradient : bool, optional
            If True, a gradient whose `value` is the force. False by default: the number alone.

        Returns
        -------
        float or structiga.gradients.ShapeGradient
            The force per length, or its derivative.

        Raises
        ------
        ValueError
                If the edge is not a whole side, the parameter lines do not cross it at a right angle, or the gradient is asked for a rational patch or a section that varies.

        See Also
        --------
        structiga.Structure.joint_results : Force and moment at the points of a joint, from its opening.
        measure_gradient : Derivatives of stresses, membrane forces and moments per length at points of the shells, also on the line of a joint.

        Notes
        -----
        The joints give nodal forces r to the first two rows of control points at the edge, added so that the moment does no work. The force per length q is the combination of the functions of the edge with the
        same nodal forces, :math:`\\int R_i\\, q\\, dL = r_i`. Since the functions have the sum 1 and contain the straight lines, resultant and moment of q are exact: they balance the loads of a shell that hangs at this edge alone, to
        rounding. This is the total force, for thin shells with the derivative of the twisting moment along the edge as in Kirchhoff's edge force. Reactions of exact supports (``fix``) at the ends of the edge are not contained. Several shells that meet at the
        line have forces with the sum of the loads on it.
        """
        x, i = self.shell.shells[shell], int(shell)
        p = x.patch
        if not isinstance(edge, str) or edge not in EDGES or x.outline is not None or hasattr(p, "_leaf") or len(p.edge(edge)) != p.P.shape[1 if edge[0] == "u" else 0]:
            raise ValueError(f"edge {edge!r} of shell {i}: a whole side u0, u1, v0 or v1 of an untrimmed patch without local refinement is needed")
        row, along = p.edge(edge), 1 if edge[0] == "u" else 0
        U, q = (p.U, p.V)[along], (p.p, p.q)[along]
        k = np.unique(U)
        if not k[0] <= t <= k[-1]:
            raise ValueError(f"t = {t} is outside the edge, which goes from {k[0]} to {k[-1]}")
        g, w = np.polynomial.legendre.leggauss(q + 2)
        s = (k[:-1, None] + np.diff(k)[:, None] * (g + 1) / 2).ravel()
        w = (np.diff(k)[:, None] * w / 2).ravel()
        uv = np.empty((len(s) + 1, 2))
        uv[:, 1 - along], uv[:, along] = ((p.U, p.V)[1 - along][0 if edge[1] == "0" else -1]), np.r_[s, t]
        F = p.functions(uv)
        R, dR = F[0].tocsr()[:, row].toarray(), F[1 + along].tocsr()[:-1, row].toarray()
        T = dR @ p.P.reshape(-1, 3)[row]
        L = np.linalg.norm(T, axis=1)
        across = F[2 - along].tocsr()[:-1] @ p.P.reshape(-1, 3)
        if np.abs(np.sum(T * across, 1) / L / np.linalg.norm(across, axis=1)).max() > 0.02:
            raise ValueError(f"edge {edge!r} of shell {i}: the parameter lines meet it more than one degree from a right angle, so that the moment would enter the force; use joint_results")
        M = R[:-1].T @ (R[:-1] * (w * L)[:, None])
        direction = np.reshape(np.array(direction, float), 3)
        a, at, K = np.zeros(x.n), np.arange(self.shell.n)[self.shell._places(i)], x.calc_K0()
        d = self.d[at]
        # the edge moves without turning or bending across, so the moment does no work. The forces of the shell on the opening of a joint (Nitsche) act on as many rows as the functions reach
        flux = [j for j in getattr(self.shell, "nitsche_joints", list)() if j[3] is not None and i in j[1:3]]
        rows = (p.p if edge[0] == "u" else p.q) + 1 if any(j[3] == i for j in flux) else 2
        both = [(3 * n[:, None] + np.arange(3)) for n in (p.edge(edge, k) for k in range(min(rows, p.P.shape[1 - along])))]
        for l in self.shell._links if rows > 2 else ():         # another joint or support whose forces act on these rows too
            for side in (0, 1) if l["b"] is not None else (0,):
                y = np.asarray(l["uv"][side])
                y = y + 1e-3 * (np.array([p.U[[0, -1]].mean(), p.V[[0, -1]].mean()]) - y)       # a little inside, where all functions of the elements differ from zero
                if (l["a"], l["b"])[side] == i and np.abs(np.asarray(l["uv"][side])[:, 1 - along] - uv[0, 1 - along]).max() > 1e-9 and p.functions(y)[0][:, np.concatenate([n[:, 0] // 3 for n in both])].count_nonzero():
                    raise ValueError(f"edge_force of shell {i}: it has {p.P.shape[1 - along]} control points across the edge {edge!r}, and at least {2 * rows} are needed to separate the forces of a joint by Nitsche's method "
                                     "from those of another joint or support: refine the shell, or use joint_results")
        # Nitsche's twisting moment ends in a single force at the ends of the line. An exact support there takes it, so its control point says nothing about the force per length; one knot less makes up for the missing equation
        test, basis = np.eye(len(row)), np.eye(len(row))
        held = [e for e in (0, -1) if flux and np.any(direction[_held(x)[row[e]]])]
        for e in held:
            if len(k) > 2:
                u = k[1] if e == 0 else k[-2]
                jump = _derivative_jump(U, q, u)
                basis = basis @ _kernel(jump @ basis)
                test = test[:, 1:] if e == 0 else test[:, :-1]
        c = test @ np.linalg.solve((test.T @ M @ basis).T, basis.T @ R[-1])
        for n in both:
            a[n.ravel()] = np.outer(c, direction).ravel()
        bonds = self.shell._k.prescribed() if any(np.any(k["value"]) for k in getattr(self.shell, "_links", ())) else np.zeros(self.shell.n)
        r = K @ d - (self.K @ self.d - bonds)[at]               # of the forces inside the shell those that joints have to balance
        value = float(a @ r)
        if not gradient:
            return value
        if x._varies or np.ptp(p.w) > 1e-14 * np.abs(p.w).max():
            raise ValueError(f"the derivative of the force at an edge of shell {i} needs a section that does not vary and a patch that is not rational")
        if np.any(bonds):
            raise ValueError("no derivative of the force at an edge with prescribed displacements of penalty supports")
        whole, l = np.zeros(self.shell.n), np.zeros(self.shell.n)
        whole[at], l[at] = a, K @ a
        total = self._propagate(l - self.K @ whole) - gr.d_KT(self.shell, None, whole, self.d)
        part = gr.d_KT(x, None, a, d)
        y = basis @ np.linalg.solve(test.T @ M @ basis, test.T @ (sum(r[n] for n in both) @ direction))        # M changes with the length of the edge
        P = np.zeros((p.n, 3))
        P[row] = -dR.T @ (T * (w * (R[:-1] @ c) * (R[:-1] @ y) / L)[:, None])
        part._P = part._P + P.reshape(part._P.shape)
        if hasattr(total, "shells"):
            total.shells[i] = total.shells[i] + part
        else:
            total = total + part
        total.value = value
        return total

    def measure_value(self, measure, uv=None, shell=None, how="pnorm", parameter=None):
        """Value of :meth:`measure_gradient` alone, without the solution of an adjoint equation.

        Parameters
        ----------
        measure : structiga.measures.Measure
            What is measured.
        uv, shell, how, parameter : optional
            As in :meth:`measure_gradient`.

        Returns
        -------
        float
            The value.
        """
        return _measure(self.shell, measure, self.d, uv, shell, how, parameter, True, True)

    def measure_gradient(self, measure, uv=None, shell=None, how="pnorm", parameter=None):
        r"""Value and derivative of a strain, resultant, stress or failure index, at a point or as a smooth maximum.

        Parameters
        ----------
        measure : structiga.measures.Measure
            What is measured.
        uv : array_like, optional
            Points of one shell: parameters (u, v), shape (m, 2), or positions (x, y, z), shape (m, 3). By default all quadrature points.
        shell : int or list of int, optional
            Number of the shell of a structure, or several. By default all shells.
        how, parameter : optional
            Smooth maximum over all points and places, see :func:`structiga.measures.smooth_maximum`. Not used for a single value. ``"integral"``: the mean of order p over the area,
            :math:`(\frac1A \int |v|^p dA)^{1/p}` with p = 8 by default, below the largest value. ``"ks_integral"``: :math:`\frac1\rho \ln \frac1A \int e^{\rho v} dA` with :math:`\rho = 50`
            by default, also below it. Both hardly depend on the mesh, and they are the only ones for trimmed shells with a moving outline. There the integral is computed with elements that are divided until it
            has converged, so that its derivative is that of the number that is returned. ``"cells"`` and ``"ks_cells"``: the p-norm and the KS function over points that stay where they are when an outline moves, as in
            :class:`structiga.strength.Strength`; for whole shells the same as ``"pnorm"`` and ``"ks"``.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Its `value` is that of the strains linear in the displacements. If the section has named parameters, their direct effect on the measure is contained in
            ``parameters``, but not in the members `A`, `B`, `D` and `shear`.

        Raises
        ------
        ValueError
            If the shell does not exist or the measure does not suit it, or if the integral of a trimmed shell does not converge to 1e-4.
        """
        g = _measure(self.shell, measure, self.d, uv, shell, how, parameter, True)
        v, e = g.value, self._propagate(g.d) + g
        e.value, e.d = v, None
        return e

    def strength(self, criterion, how="pnorm", parameter=None, shell=None):
        """Largest failure index, reserve factor, and a smooth bound with gradients.

        Parameters
        ----------
        criterion : structiga.measures.Measure
            For example :func:`structiga.strength.tsai_wu`.
        how : str, optional
            Smooth bound: ``"pnorm"``, the default, or ``"ks"``.
        parameter : float, optional
            Its exponent, 20 by default, or factor, 50 by default.
        shell : int or list of int, optional
            Shells that are checked. By default all.

        Returns
        -------
        structiga.strength.Strength
            Index, place and bound.
        """
        from .strength import Strength
        return Strength(self, criterion, None, how, parameter, shell)

    def reserve_factor(self, criterion, fixed, how="pnorm", parameter=None, shell=None):
        """Factor of these loads up to first ply failure, while the loads of another solution stay as they are.

        Parameters
        ----------
        criterion : structiga.measures.FailureIndex
            For example :func:`structiga.strength.tsai_wu`.
        fixed : Static
            Solution of the same shell with the fixed loads, such as the temperature after curing or the weight. Without such loads, :meth:`strength` has the reserve factor.
        how, parameter, shell : optional
            As in :meth:`strength`.

        Returns
        -------
        structiga.strength.ReserveWithFixed
            The factor, a smooth bound and its gradient.
        """
        from .strength import ReserveWithFixed
        return ReserveWithFixed(self, fixed, criterion, how, parameter, shell)

    def compliance_gradient(self):
        """Derivative of the compliance.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of ``f . d``, with that of the loads.
        """
        g = self.gradient(self.f) + gr.d_fext(self.shell, self.d)
        if self.shell._holds:
            g = g + gr.d_fext_held(self.shell, self.d)
        g.value = self.compliance
        return g


def _point_gradient(result, uv, direction, d, shell):
    s, place = result.shell, uv
    uv, shell = s._spot(uv, shell, sided=False)
    if len(uv) != 1:
        raise ValueError(f"one point is needed, not {len(uv)}")
    uv = uv[0]
    e = _axis(direction)
    s.shells[shell].patch.functions(uv)
    l = (shell, "point", "point", e, float(uv[0]), float(uv[1]))
    g = result.gradient(s._k.load([l], []))
    v = g.value
    g = g + gr._get(s, s._k.load_adjoint([l], [], d, []))       # the functions at the point depend on the weights
    moved = s._slide(place, shell, uv, e, d)
    if moved:
        g = g + gr._like(gr._embed(s, shell, 0.0, np.zeros_like(s.shells[shell].patch.P), np.zeros_like(s.shells[shell].patch.w), moved=moved), g, s)
    g.value = v
    return g


def _area(shell, uv, c):
    """Area ratios J of the surface at points, and the derivatives of sum(c J) with respect to control points and weights."""
    R, X, w = shell.patch.functions(uv), shell.patch.P.reshape(-1, 3), shell.patch.w.ravel()
    A = [R[1] @ X, R[2] @ X]
    n = np.cross(*A)
    J = np.linalg.norm(n, axis=1)
    n = n * (np.asarray(c) / J)[:, None]
    g, x = [np.cross(A[1], n), np.cross(n, A[0])], R[0] @ X
    gw = sum(np.sum((R[j].T @ q) * X, 1) - R[j].T @ np.sum(q * x, 1) - R[0].T @ np.sum(q * a, 1) for j, q, a in zip((1, 2), g, A)) / w
    return J, R[1].T @ g[0] + R[2].T @ g[1], gw


def _finer(shell, parts, degree):
    """Rule with divided elements, area ratios and points in space. The shell keeps the last eight: the states of a path or of a motion ask for the same ones."""
    of = shell.patch, shell._spline
    if getattr(shell, "_kept", (None, None))[0] != of:
        shell._kept = of, {}
    kept, key = shell._kept[1], (degree, *(p.tobytes() for p in parts))
    if key not in kept:
        rule = shell.finer(*parts, degree)
        R, X = shell.patch.functions(rule[0]), shell.patch.P.reshape(-1, 3)
        if len(kept) == 8:
            kept.pop(next(iter(kept)))
        kept[key] = *rule, np.linalg.norm(np.cross(R[1] @ X, R[2] @ X), axis=1), R[0] @ X
    return kept[key]


def _converged(shell, values, f, tol=1e-9, most=8):
    """Rule for the integral of 1 + f(v) over a trimmed shell, with elements divided where it is not yet accurate: places, weights, outline, area ratios and values v at the places, and the relative error that is
    left. values(uv, X) gives the values at places with the points X in space.

    The derivative of the integral is that of its sum only as far as the sum is the integral, because the points in cut elements move with the outline."""
    if hasattr(shell.patch, "leaves"):
        return _converged_locally(shell, values, f, tol, most)
    lines = shell._lines
    parts, last = [np.ones(len(x) - 1, int) for x in lines], None
    size = [len(p) for p in parts]
    while True:
        for degree in (20, 30) if last is None else (30,):      # the first comparison is with a lower degree
            uv, w, own, outline, J, X = _finer(shell, parts, degree)
            v = values(uv, X)
            each = np.bincount(own, w * J * (1 + np.sum(f(v), 1)), size[0] * size[1]).reshape(size)
            last = each if degree == 20 else last
        if not np.all(np.isfinite(each)):
            return uv, w, outline, J, v, np.inf
        change = np.abs(each - last)
        error = change.sum() / each.sum()
        if error < tol or max(p.max() for p in parts) >= most:
            return uv, w, outline, J, v, float(error)
        more = change > 0.1 * tol * each.sum() / np.sqrt(each.size)
        parts, last = [np.where(more.any(1 - k), 2 * p, p) for k, p in enumerate(parts)], each


def _converged_locally(shell, values, f, tol, most):
    """The same for a locally refined patch. The lines of its small elements, drawn through the whole patch, would give millions of points. Only the points in cut elements move, so only these need the integral; the points of whole elements are those of the stiffness."""
    last, n, whole, X0 = None, 1, None, shell.patch.P.reshape(-1, 3)
    for n, degree in [(1, 20)] + [(k, 30) for k in (1, 2, 4, 8) if k <= most]:
        key = shell.patch, shell._spline, n, degree
        kept = shell.__dict__.setdefault("_cut_rules", {})
        if key not in kept:
            uv, w, own, outline, fixed = shell.finer_cut(n, degree)
            uv, w, m = np.concatenate([uv, shell.points[0][fixed]]), np.r_[w, shell.points[1][fixed]], len(own)
            R = shell.patch.functions(uv)
            kept.clear()                                        # one at a time: a rule can have some 1e5 points
            kept[key] = uv, w, own, outline, m, np.linalg.norm(np.cross(R[1] @ X0, R[2] @ X0), axis=1), R[0] @ X0
        uv, w, own, outline, m, J, X = kept[key]
        v = values(uv, X)
        each = w * J * (1 + np.sum(f(v), 1))
        total, each = each.sum(), np.bincount(own, each[:m], len(shell.patch.leaves))
        if not np.isfinite(total):
            return uv, w, outline, J, v, np.inf
        error = np.inf if last is None else float(np.abs(each - last).sum() / total)
        last = each
        if error < tol or len(uv) > 400_000:
            break
    return uv, w, outline, J, v, error


def _integral(model, measure, d, use, how, p, linear, only=False, load=1.0):
    """Mean of order p, or of Kreisselmeier and Steinhauser, of a measure over the area, with the derivatives as in _measure. The outline of a trimmed shell adds the integrand there times the area that it sweeps."""
    r, I, A, error, zone = [], 0.0, 0.0, 0.0, _zone(model, measure)

    def value_at(s, q, at, X=None):
        v = measure._value(measure._at(s, q, at, linear, load)[0])[0].reshape(len(at), -1)
        return v if zone is None else v * zone.factor(s.patch.evaluate(at) if X is None else X)[:, None]
    top = -np.inf
    for i in use:
        s, q = model.shells[i], d[model._places(i)]
        v = value_at(s, q, s.points[0])
        top = max(top, (np.abs(v) if how == "integral" else v).max())
        r.append((i, s, q))
    if how == "integral":
        if top == 0:
            raise ValueError("the measure is zero everywhere: its mean has no derivative")
        f = np.errstate(over="ignore")(lambda v: (np.abs(v) / top)**p)
        df = lambda v: p / top * (np.abs(v) / top)**(p - 1) * np.sign(v)
    else:
        f = np.errstate(over="ignore")(lambda v: np.exp(p * (v - top)))
        df = lambda v: p * f(v)
    rules = []
    for i, s, q in r:
        if s.outline is not None and len(s.outline[0]) and getattr(s, "_spline", None) is not None:      # points that move with the outline
            at, w, outline, J, v, e = _converged(s, lambda at, X: value_at(s, q, at, X), f)
            error = max(error, e)
        else:
            (at, w), outline = s.points, s.outline
            J, v = _area(s, at, np.ones(len(at)))[0], value_at(s, q, at)
        rules.append((at, w, outline))
        I, A = I + np.sum(w * J * np.sum(f(v), 1)), A + np.sum(w * J)
    if not error <= 1e-4:                                       # also if the powers overflow
        raise ValueError(f"the mean of the order {p:g} is not accurate: the quadrature of the stresses in the cut elements still changes by {error:.1g} of the integral, so that its derivative would be wrong: use a lower order or more elements")
    value, factor = (float(top * (I / A)**(1 / p)), top * (I / A)**(1 / p) / p) if how == "integral" else (float(top + np.log(I / A) / p), 1 / p)
    if only:
        return value
    total = None
    for (i, s, q), (at, w, outline) in zip(r, rules):           # d value = factor (dI / I - dA / A)
        x, back = measure._at(s, q, at, linear, load)
        u, dv = measure._value(x)
        place, one = (None, 1.0) if zone is None else _seen(zone, s, at)
        v = u.reshape(len(at), -1) * one
        J, gP, gw = _area(s, at, factor * w * (np.sum(f(v), 1) / I - 1 / A))
        k = factor / I * (w * J)[:, None] * df(v)
        near = None if zone is None else zone.gradient(i, place, np.sum(k * u.reshape(k.shape), 1))
        a, moved = back(_factors((k * one).reshape(u.shape), dv)), {}
        if outline is not None and len(outline[0]):
            uv, rates = outline
            v = value_at(s, q, uv)
            moved = dict(zip(s.patch.names, ((factor * _area(s, uv, np.ones(len(uv)))[0] * (np.sum(f(v), 1) / I - 1 / A)) @ rates).tolist()))
        g = gr._embed(model, i, 0.0, a.P + gP.reshape(a.P.shape), a.w + gw.reshape(a.w.shape), a.d, a._own, gr._add(moved, a.moved), a.fields)
        g = g if near is None else _plus(g, near)
        total = g if total is None else total + g
    total.value = value
    return total


def _zone(model, measure):
    if getattr(measure, "_zone", None) is None:
        return None
    from .strength import _Zone
    return _Zone(model, *measure._zone)


def _seen(zone, s, at):
    from .fields import _Place
    p = _Place(s.patch, at)
    return p, zone.factor(p.X)[:, None]


def _plus(g, near):
    """Sum with a gradient that has no part for the displacements."""
    d = g.d
    g = g + near
    g.d = d
    return g


def _factors(k, dv):
    """Factors of the components from those of the values: dv holds the derivatives, or does it itself."""
    return dv(k) if callable(dv) else k[..., None] * dv


def _measure(model, measure, d, uv, shell, how, parameter, linear, only=False, load=1.0, each=False):
    """As :func:`_measured`, with the temperatures that stay constant."""
    with model._warmed(load) as load:
        return _measured(model, measure, d, uv, shell, how, parameter, linear, only, load, each)


def _measured(model, measure, d, uv, shell, how, parameter, linear, only=False, load=1.0, each=False):
    """The measure and its derivatives at fixed displacements; the member `d` is that for the displacements. only: the value alone; each: and all values, as (shell, points, shares of the cells, values)."""
    if not hasattr(measure, "_value"):
        raise TypeError(f"measure {measure!r}: a measure is needed, as measures.stress('11'), measures.von_mises() or strength.tsai_wu(), with parentheses")
    use = model._which(shell)
    if uv is not None and how not in ("integral", "ks_integral"):
        if len(use) > 1 and _place(uv).shape[1] == 2:
            raise ValueError("points (u, v) belong to one shell: give its number")
        given = uv
        uv, k = model._spot(uv, shell)
        use = [k]
    if how in ("integral", "ks_integral"):
        if uv is not None:
            raise ValueError(f"how={how!r} is a mean over the whole shell: points (u, v) have no meaning for it")
        p = {"integral": 8.0, "ks_integral": 50.0}[how] if parameter is None else float(parameter)
        if not (p >= 1 if how == "integral" else p > 0):
            raise ValueError(f"exponent {p} of the mean: at least 1 is needed" if how == "integral" else f"factor {p} of the KS mean: it must be positive")
        return _integral(model, measure, d, use, how, p, linear, only, load)
    cells = how in ("cells", "ks_cells")
    if uv is None and not cells and not (how == "largest" and only) and any(model.shells[i].outline is not None for i in use):
        raise ValueError(f"how={how!r} is a sum over quadrature points, and those of a trimmed shell change with its outline: use how='integral', the mean of order p over the area, or 'ks_integral', or 'cells' for a bound over points that stay")
    zone = _zone(model, measure)
    r = []
    for i in use:
        s, q = model.shells[i], d[model._places(i)]
        at, share, rates = (s.points[0], None, None) if uv is None else (uv, None, None)
        if cells and uv is None and s.outline is not None:
            if getattr(s, "_spline", None) is None:
                raise ValueError(f"how={how!r}: the shell {i} is a trimmed patch without its CAD face; use Structure.from_shape, or how='integral'")
            at, share, rates = s.shares()
        x, back = measure._at(s, q, at, linear, load)
        v, dv = measure._value(x)
        place, one = (None, 1.0) if zone is None else _seen(zone, s, at)
        r.append((i, back, v, dv, at, share, rates, place, np.reshape(one, (-1,) + (1,) * (v.ndim - 1)) if zone is not None else 1.0))
    if zone is not None and not any(np.any(x[8]) for x in r):
        raise ValueError(f"no point is farther than {zone.distance:.3g} from the places that are left out")
    v = np.concatenate([(x[2] * x[8]).ravel() for x in r])
    if cells:
        weight = np.concatenate([np.repeat(np.ones(len(x[4])) if x[5] is None else _counted(x[5])[0], x[2][0].size) for x in r])
        value, c, by = _weighted(v, weight, how, parameter)
    else:
        value, c = (float(v[0]), np.ones(1)) if len(v) == 1 else smooth_maximum(v, how, parameter)
    if only:
        return (value, [(x[0], x[4], np.ones(len(x[4])) if x[5] is None else x[5], x[2] * x[8]) for x in r]) if each else value
    total, first = None, 0
    for i, back, v, dv, at, share, rates, place, one in r:
        k = c[first:first + v.size].reshape(v.shape)
        moved = {}
        if share is not None:
            w = _counted(share)[1] * by[first:first + v.size].reshape(len(at), -1).sum(1)
            moved = dict(zip(model.shells[i].patch.names, (w @ rates).tolist()))
        first += v.size
        a = back(_factors(k * one, dv))
        g = gr._embed(model, i, 0.0, a.P, a.w, a.d, a._own, gr._add(moved, a.moved), a.fields)
        if zone is not None:
            g = _plus(g, zone.gradient(i, place, np.sum((k * v).reshape(len(at), -1), 1)))
        total = g if total is None else total + g
    if uv is not None and _place(given).shape[1] == 3:
        moved = _shifted(model, use[0], given, uv, lambda at: _measured(model, measure, d, at, use[0], how, parameter, linear, True, load))
        if moved:
            total = total + gr._like(gr._embed(model, use[0], 0.0, np.zeros_like(model.shells[use[0]].patch.P), np.zeros_like(model.shells[use[0]].patch.w), moved=moved), total, model)
    total.value = value
    return total


def _shifted(model, i, place, uv, f):
    """Derivatives of f(places) because points given in space move over the shell i. They need the third derivatives of the displacements, so they are differences of the fourth order along the way of the points."""
    ways = [model._drift(x, i, y) for x, y in zip(place if np.ndim(place) == 2 else [place], uv)]
    P, r = model.shells[i].patch, {}
    lo, hi = np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
    for k, n in enumerate(ways[0][0]):
        v = np.array([D[:, w.index(n)] if n in w else np.zeros(2) for w, D in ways])
        if np.any(v):
            h = 1e-3 / np.abs(v / (hi - lo)).max()
            with warnings.catch_warnings():                     # at a rim these steps reach a little into the cutout, where the surface goes on
                warnings.simplefilter("ignore")
                y = [f(np.clip(uv + c * h * v, lo, hi)) for c in (-2, -1, 1, 2)]
            r[n] = float(y[0] - 8 * y[1] + 8 * y[2] - y[3]) / (12 * h)
    return r


def _counted(share):
    """Weight of a cell with this share inside the outline, and its derivative: 1 from a half on, 0 up to a quarter, where the middle lies far outside and the stresses there mean nothing, with a smooth passage between."""
    t = np.clip(4 * share - 1, 0, 1)
    return t * t * (3 - 2 * t), 24 * t * (1 - t)


def _weighted(v, w, how, parameter):
    """Smooth maximum of numbers with weights, which count like the number of equal ones, and its derivatives with respect to the numbers and the weights."""
    if how == "cells":
        p = 20.0 if parameter is None else float(parameter)
        if not p >= 1:
            raise ValueError(f"exponent {p} of the p-norm: at least 1 is needed")
        m = np.abs(v[w > 0]).max(initial=0)
        if m == 0:
            return 0.0, np.zeros_like(v), np.zeros_like(v)
        r = np.where(w > 0, np.abs(v) / m, 0)
        s = np.sum(w * r**p)
        return float(m * s**(1 / p)), np.sign(v) * w * r**(p - 1) * s**(1 / p - 1), m / p * s**(1 / p - 1) * r**p
    rho = 50.0 if parameter is None else float(parameter)
    if not rho > 0:
        raise ValueError(f"factor {rho} of the KS function: it must be positive")
    m = v[w > 0].max()
    e = np.where(w > 0, np.exp(np.minimum(rho * (v - m), 0)), 0)
    s = np.sum(w * e)
    return float(m + np.log(s) / rho), w * e / s, e / s / rho


class _Free:
    """Natural modes with a given symmetric stiffness, for the search for flutter."""

    def __init__(self, shell, K, k, rotary):
        Z = shell.reduction[0]
        if abs(K - K.T).max() > 1e-9 * abs(K).max():
            raise ValueError("flutter: the constant loads follow the shell and are not conservative, their stiffness is not symmetric: this is not possible")
        self._K, self._M = K, shell.calc_M(rotary)
        A, M = reduced(Z, K), reduced(Z, self._M)
        _structsolve()
        lam, V = frequencies(A, M, min(k + 3, A.shape[0] - 2))
        o = np.argsort(lam)
        if not lam[o[0]] > 0:
            raise ValueError("the shell is not stable under the constant loads alone")
        self._eig, V = lam[o], V[:, o]
        self._modes = _modes(shell, V / np.sqrt(np.sum(V * (M @ V), 0)))


class _Part:
    """The share of some of the loads in a linear solution."""

    def __init__(self, whole, f, d, pull):
        self.whole, self.f, self.d, self._pull = whole, f, d.view(LinearState), pull

    def _propagate(self, l):
        w = self.whole
        psi = w.adjoint(l)
        g = self._pull(w.shell, psi) - gr.d_KT(w.shell, None, psi, self.d)
        t = _tilts(w.shell, [(self.f - w.K @ self.d, psi), (l - w.K @ psi, self.d)])
        return g if t is None else g - t


def _about(shell, state):
    """Tangent stiffness of a linear state with all its loads."""
    K = state.K + shell.calc_KG(state.d) - (shell.calc_KL() if shell.follower else 0 * state.K)
    L = shell._held_tangent()
    return K if L is None else K - L


def _prestressed(shell, K, part, with_displacements=False):
    """The stiffness with the stresses and the load stiffness of the constant loads."""
    if part is None:
        return K
    K, L = K + shell.calc_KG(part.d, with_displacements), shell._held_tangent()
    return sp.csr_matrix(K if L is None else K - L)


def _d_prestressed(shell, part, a, b, with_displacements=False):
    """Derivative of a . K b for that stiffness, without the terms of supports that turn with the geometry."""
    g = gr.d_KT(shell, None, a, b)
    if part is None:
        return g
    G = gr.d_KG(shell, part.d, a, b, with_displacements)
    g = g + G + part._propagate(G.d)
    return g - gr.d_KL_held(shell, None, a, b) if shell._dead_and_held()[1] else g


class InertiaRelief(Static):
    r"""Linear static solution of a model that can move as a rigid body, with its loads balanced by inertia forces.

    Parameters
    ----------
    shell : Shell or Structure
        Model with mass, whose supports, such as planes of symmetry, leave at least one rigid motion free.

    Attributes
    ----------
    d : numpy.ndarray
        Displacements relative to the axes that move with the mass: orthogonal to all free rigid motions in the sense of the mass matrix, shape (n,).
    f : numpy.ndarray
        Loads together with the inertia forces, shape (n,). They are in equilibrium.
    acceleration : numpy.ndarray
        Acceleration of the control points as a rigid body, shape (n,).
    center : numpy.ndarray
        Centre of mass, shape (3,).
    linear, angular : numpy.ndarray
        Acceleration of the centre of mass and angular acceleration, shape (3,) each.

    Raises
    ------
    ValueError
        If no rigid motion is free, the model has no mass, or displacements are prescribed; or if the equations were not solved, as in :class:`Static`.

    See Also
    --------
    Static : Model with supports.

    Notes
    -----
    With the free rigid motions in the columns of :math:`R`, the accelerations follow from :math:`R^T M R\, \alpha = R^T f`, and [1]_

    .. math::

        K d = f - M R \alpha, \qquad R^T M d = 0 .

    The right side is orthogonal to :math:`R`, so the singular equations have a solution, and the second condition chooses the rigid part of :math:`d`. A support that holds the body without stress would change this part
    only; strains and stresses are the same. In the isogeometric shell a small rigid rotation is an exact field of the control points, so :math:`K R = 0` up to rounding.

    With :math:`\psi` from :math:`K \psi = l + M R b`, :math:`b = -(R^T M R)^{-1} R^T l`, :math:`R^T M \psi = 0`, a function :math:`J = l \cdot d` has the derivative

    .. math::

        J' = \psi^T (f' - K' d - M' R \alpha - M R' \alpha) + b^T (R'^T M d + R^T M' d) .

    References
    ----------
    .. [1] A. R. Barnett, T. W. Widrick and D. R. Ludwiczak, "Closed-form static analysis with inertia relief and displacement-dependent loads using a MSC/NASTRAN DMAP alter", NASA TM-106836, 1995.
    """

    def __init__(self, shell):
        gr._no_contact(shell, "linear static analysis")
        if not all(s.section._heavy for s in shell.shells):
            raise ValueError("inertia relief: a section has no mass per area")
        self.shell = shell
        self.K, self.M, load = shell.calc_K0(), shell.calc_M(), shell.calc_fext() + shell._held_force()
        Z, d0 = shell.reduction
        if np.any(d0) or any(np.any(l["value"]) for l in shell._links):
            raise ValueError("inertia relief: displacements are prescribed; the loads must be forces")
        X = np.concatenate([s.patch.P.reshape(-1, 3) for s in shell.shells])
        self._rigid = lambda a: np.r_[(a[:3] + np.cross(a[3:], X)).ravel(), np.zeros(shell.n - X.size)]
        m = self._rigid(np.r_[1.0, np.zeros(5)]) @ (self.M @ np.stack([self._rigid(e) for e in np.eye(6)], 1))
        self.center = np.array([self._rigid(np.eye(6)[k]) @ (self.M @ X_) for k, X_ in enumerate(np.r_[(np.eye(3)[k] * X).ravel(), np.zeros(shell.n - X.size)] for k in range(3))]) / m[0]
        # rigid motions in units of the size of the model, about the centre of mass
        L = np.ptp(X, 0).max()
        T = np.block([[np.eye(3), np.stack([np.cross(self.center, e) for e in np.eye(3)], 1)], [np.zeros((3, 3)), np.eye(3)]]) @ np.diag([1, 1, 1] + 3 * [1 / L])
        R = np.stack([self._rigid(t) for t in T.T], 1)
        rows = shell._constraints()[0]
        G = R.T @ (self.K @ R) / np.abs(self.K).max()           # supports by penalty
        if rows:
            C = sp.vstack(rows) @ R
            G = G + C.T @ C
        e, V = np.linalg.eigh(G)
        free = e < 1e-13 * max(e[-1], 1.0)
        if not free.any():
            raise ValueError("inertia relief: the supports leave no rigid motion free, use static()")
        N = T @ V[:, free]                                      # the same motions as velocity of the origin and spin
        self._N, self._R = N, R @ V[:, free]
        MR = self.M @ self._R
        self._mass, self._MR = np.linalg.inv(self._R.T @ MR), MR
        a = self._mass @ (self._R.T @ load)
        self._a = N @ a
        self.acceleration, self.angular = self._R @ a, self._a[3:]
        self.linear = self._a[:3] + np.cross(self.angular, self.center)
        self.f = load - MR @ a
        # hold as many unknowns as there are motions, where they are largest
        Y = _lu(Z.T @ Z).solve(Z.T @ self._R)
        Kr = reduced(Z, self.K)
        k = np.sqrt(np.maximum(Kr.diagonal(), 0))               # the unknowns of trimmed shells are scaled
        held = la.qr((k[:, None] * Y).T, pivoting=True, mode="economic")[2][:Y.shape[1]]
        keep = np.setdiff1d(np.arange(Y.shape[0]), held)
        self._Z = sp.csr_matrix(sp.csc_matrix(Z)[:, keep])
        self._factor = _Factor(Kr[keep][:, keep])
        q, self.backward_error = self._factor.solve(self._Z.T @ self.f)
        d = self._Z @ q
        n = 3 * shell._first[-1]
        self.accuracy = float(np.abs(self._centred(self._factor.rounding(self.K, self._Z, d)))[:n].max() / max(np.abs(self._centred(d)[:n]).max(), 1e-300))
        self.d = self._centred(d).view(LinearState)
        if not (self.backward_error <= 1e-10 and self.accuracy <= 1e-2):
            raise ValueError(f"the linear equations were not solved: backward error {self.backward_error:.3g}, estimated error of the displacements {self.accuracy:.3g}")

    def _centred(self, d):
        return d - self._R @ (self._mass @ (self._MR.T @ d))

    def adjoint(self, l):
        """Solution for another load, which is balanced in the same way.

        Parameters
        ----------
        l : array_like
            Shape (n,).

        Returns
        -------
        numpy.ndarray
            Displacements, shape (n,).
        """
        l = np.asarray(l, float)
        return self._centred(self._Z @ self._factor.solve(self._Z.T @ (l - self._MR @ (self._mass @ (self._R.T @ l))))[0])

    def _propagate(self, l):
        s, psi, l = self.shell, self.adjoint(l), np.asarray(l, float)
        b = -self._mass @ (self._R.T @ l)
        spin, u = (self._N @ b)[3:], self._R @ b
        g = gr.d_fext(s, psi) - gr.d_KT(s, None, psi, self.d) - gr.d_M(s, psi, self.acceleration) + gr.d_M(s, u, self.d)
        if s._holds:
            g = g + gr.d_fext_held(s, psi)
        # the rigid motions are fields of the control points and change with them: a + w x P
        n = 3 * s._first[-1]
        Mp, Md = ((self.M @ v)[:n].reshape(-1, 3) for v in (psi, self.d))
        P = np.cross(self._a[3:], Mp) + np.cross(Md, spin)
        for i, x in enumerate(s.shells):
            t = P[s._first[i]:s._first[i + 1]]
            (g if s.shells[0] is s else g.shells[i]).P += t.reshape(x.patch.P.shape)
        t = _tilts(s, [(self.f - self.K @ self.d, psi), (l + self.M @ u - self.K @ psi, self.d)])
        return g if t is None else g - t

    def compliance_gradient(self):
        """Derivative of the compliance.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of the work of the loads and inertia forces on the displacements, ``f . d``, which is that of the loads alone.
        """
        load = self.shell.calc_fext() + self.shell._held_force()
        g = self.gradient(load) + gr.d_fext(self.shell, self.d)
        if self.shell._holds:
            g = g + gr.d_fext_held(self.shell, self.d)
        g.value = self.compliance
        return g


class Eigenvalues(Shown):
    """Eigenvalues with the check for clusters. Derived classes give `values`, `modes` and `_pair(i, j)`."""

    __getattr__ = pointing(_EIGEN)                      # only for names that do not exist

    def _all_states(self):
        return np.asarray(self.modes, float).T, np.asarray(self.values, float), True, True

    def cluster(self, i, gap=1e-3):
        """Numbers of the eigenvalues that are equal or nearly equal to one of them.

        Parameters
        ----------
        i : int
            Number of the eigenvalue, from 0.
        gap : float, optional
            Neighbours that differ by less than this fraction belong together, 1e-3 by default.

        Returns
        -------
        list of int
            Consecutive numbers that contain `i`.

        Raises
        ------
        ValueError
            If the eigenvalue was not computed, or the cluster may continue beyond the last computed one.
        """
        v = self._all
        if not 0 <= i < len(self.values):
            raise ValueError(f"eigenvalue {i} was not computed: there are {len(self.values)}")
        near = lambda a, b: abs(v[a] - v[b]) <= gap * max(abs(v[a]), abs(v[b])) or max(abs(v[a]), abs(v[b])) <= self._zero
        lo = hi = i
        while lo > 0 and near(lo - 1, lo):
            lo -= 1
        while hi + 1 < len(v) and near(hi, hi + 1):
            hi += 1
        if hi == len(v) - 1 and not self._complete:
            raise ValueError(f"eigenvalue {i} belongs to a group of nearly equal ones that goes on beyond the {len(v)} computed: ask for more")
        return list(range(lo, hi + 1))

    def gradient(self, i=0, gap=1e-3):
        """Derivative of a single eigenvalue.

        Parameters
        ----------
        i : int, optional
            Number of the eigenvalue, from 0.
        gap : float, optional
            Smallest relative distance to the neighbours at which the eigenvalue counts as single, 1e-3 by default.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative with respect to the control points and weights.

        Raises
        ------
        RepeatedEigenvalueError
            If the eigenvalue is repeated or nearly so: it then has no gradient, or one that is valid only for tiny changes. Use :meth:`cluster_gradient`.
        """
        c = self.cluster(i, gap)
        if len(c) > 1:
            raise RepeatedEigenvalueError(f"eigenvalues {c[0]} to {c[-1]} are equal within {gap:g}: {self.values[c[0]:c[-1] + 1]}. A single one has no gradient; use cluster_gradient")
        return self._scale(i, self._pair(i, i))

    def cluster_gradient(self, i=0, gap=1e-3):
        r"""Derivatives of a group of repeated or nearly equal eigenvalues.

        Parameters
        ----------
        i : int, optional
            Number of any eigenvalue of the group. 0 by default.
        gap : float, optional
            As in :meth:`cluster`.

        Returns
        -------
        tuple
            The gradient of the mean of the group, and a function ``split(dP, dw=None)`` that returns the derivatives of the single eigenvalues
            along a direction of the control points and weights, in increasing order. A dictionary ``{name: change}`` in the place of `dP` is a direction of the design parameters.

        Notes
        -----
        With the modes :math:`\phi_i` of the group, the derivatives along one direction are the eigenvalues of the matrix
        :math:`\phi_i^T (K' - \omega^2 M') \phi_j` [1]_, here for frequencies. They depend on the direction in a way that is not linear, so
        that no gradient exists; the trace, and so the mean, has one. For nearly equal eigenvalues the mean of the group is used in the
        matrix, and the results are those of the group as if it were repeated.

        References
        ----------
        .. [1] A. P. Seyranian, E. Lund and N. Olhoff, "Multiple eigenvalues in structural optimization problems", *Structural Optimization* 8 (1994)
           207-227. doi:10.1007/BF01742705
        """
        c = self.cluster(i, gap)
        m = len(c)
        G = {(a, b): self._scale(c[a], self._pair(c[a], c[b], float(np.mean(self._eig[c])))) for a in range(m) for b in range(a, m)}
        mean = G[0, 0] * (1 / m)
        for a in range(1, m):
            mean = mean + G[a, a] * (1 / m)
        mean.value = float(np.mean(self.values[c]))

        def split(dP, dw=None):
            A = np.zeros((m, m))
            for (a, b), g in G.items():
                if isinstance(dP, dict):
                    p = g.parameters
                    A[a, b] = A[b, a] = sum(p[n] * x for n, x in dP.items())
                    continue
                A[a, b] = A[b, a] = np.sum(g.P * np.reshape(dP, g.P.shape)) + (0 if dw is None else np.sum(g.w * np.reshape(dw, g.w.shape)))
            return np.linalg.eigvalsh(A)
        return mean, split


class Frequencies(Eigenvalues):
    r"""Natural frequencies and modes.

    Parameters
    ----------
    shell : Shell
        Model; loads are not used.
    k : int
        Number of frequencies. 5 by default.
    rotary : bool, optional
        Include rotary inertia. By default only in shells with transverse shear.
    state : Static, Nonlinear or tuple, optional
        As in ``Shell.frequencies``.

    Attributes
    ----------
    values : numpy.ndarray
        Angular frequencies (radians per time), in increasing order.
    modes : numpy.ndarray
        Modes in the columns, shape (n, k), with ``phi' M phi = 1``. The first component larger than half of the largest one is positive.

    Raises
    ------
    ValueError
        If the section has no mass, displacements are prescribed without a loaded state, or the state belongs to another model or is not stable.

    Notes
    -----
    :math:`K \phi = \omega^2 M \phi`, and for a single eigenvalue
    :math:`2 \omega\, \omega' = \phi^T (K' - \omega^2 M') \phi`. Rigid motions of a free shell have frequencies that are zero up to rounding; they
    form one group and have no gradient.

    Loads have no effect without a `state`, also those that ``hold_loads`` keeps constant. About a state both kinds act.

    About a loaded state, :math:`K` is the tangent stiffness there, with the load stiffness: :math:`K + K_G(d) - K_L` for the linear solution :math:`d`, and :math:`K_T(d) - \lambda K_L(d)`
    for a step of a nonlinear path. The frequency vanishes at a buckling or limit load. The derivative contains the change of the state by its adjoint solution.
    """

    def __repr__(self):
        return f"Frequencies({_few(self.values)} rad per time)"

    def __init__(self, shell, k=5, rotary=None, state=None):
        _count(k)
        gr._no_contact(shell, "frequencies")
        if not all(s.section._heavy for s in shell.shells):
            raise ValueError("a section has no mass per area")
        self.shell, self.rotary, self._step = shell, rotary, -1
        if isinstance(state, tuple):
            state, self._step = state
        if state is not None and not (isinstance(state, (Static, Nonlinear)) and state.shell is shell):
            raise ValueError("state: a result of static() or nonlinear() of the same model is needed")
        self.state, self._at = state, state.d[self._step] if isinstance(state, Nonlinear) else None
        Z, d0 = shell.reduction
        if np.any(d0) and state is None:
            raise ValueError("prescribed displacements have no meaning for free vibrations without a loaded state")
        if state is None:
            self._K = shell.calc_K0()
        elif isinstance(state, Static):
            self._K = _about(shell, state)
        else:
            self._K = state._jacobian(self._step)
        if state is not None and shell._turns and abs(self._K - self._K.T).max() > 1e-9 * abs(self._K).max():
            raise ValueError("the loads that follow the shell are not conservative: the stiffness of the loaded state is not symmetric")
        self._M = shell.calc_M(rotary, self._at)
        K, M = reduced(Z, self._K), reduced(Z, self._M)
        m = min(k + 3, K.shape[0] - 2)                          # some more, to see the neighbours of the last one
        _structsolve()
        lam, V = frequencies(K, M, m)
        o = np.argsort(lam)
        lam, V = lam[o], V[:, o]
        V = V / np.sqrt(np.sum(V * (M @ V), 0))
        if state is not None and lam[0] < -1e-9 * np.abs(lam).max():
            raise ValueError(f"the loaded state is not stable: the square of the lowest frequency is {lam[0]:.6g}" + (". The state of static() leaves out what holds a shell that bends: try state=model.nonlinear()" if isinstance(state, Static) else ""))
        if isinstance(state, Static):
            bent(shell, state.d, _modes(shell, V[:, :k]), lam[:k])
        # what the rounding of K leaves of a rigid motion is zero; compared with each other alone, several such numbers would look like frequencies
        lam = np.where(np.abs(lam) <= 2e-14 * np.sum(np.abs(V) * (abs(K) @ np.abs(V)), 0), 0.0, lam)
        self._eig = lam
        self._all = np.sqrt(np.maximum(lam, 0))
        self._zero = 1e-5 * self._all.max()
        self._complete = m >= K.shape[0] - 2 and m < k + 3
        self._modes = _modes(shell, V)
        self.values, self.modes = self._all[:k], _marked(self._modes[:, :k], state)
        self._k = k

    def _pair(self, i, j, mean=None):
        s, a, b, w2, path = self.shell, self._modes[:, i], self._modes[:, j], self._eig[i] if mean is None else mean, self.state
        g = (gr.d_KT if path is None else gr.d_inner_tangent)(s, self._at, a, b) - w2 * gr.d_M(s, a, b, self.rotary, self._at)
        if isinstance(path, Static):
            G = gr.d_KG(s, path.d, a, b)
            g = g + G + path._propagate(G.d)
            if s.follower:
                g = g - gr.d_KL(s, None, a, b)
        elif path is not None:
            if s.follower:
                g = g - float(path.load_factors[self._step]) * gr.d_KL(s, self._at, a, b)
            g = g + path.gradient(g.d, self._step)
        r = lambda v: w2 * (self._M @ v) - self._K @ v
        t = _tilts(s, [(r(a), b), (r(b), a)])
        g = g if t is None else g + t
        g.d = None
        return g

    def _scale(self, i, g):
        if self._all[i] <= self._zero:
            raise RepeatedEigenvalueError(f"frequency {i} is that of a rigid motion ({self._all[i]:.3g}): it has no gradient")
        g = g * (0.5 / self._all[i])
        g.value = self._all[i]
        return g


class Buckling(Eigenvalues):
    r"""Linear buckling load factors and modes.

    Parameters
    ----------
    shell : Shell
        Model with loads or prescribed displacements.
    k : int
        Number of load factors. 5 by default.
    displacements : bool, optional
        Include the linear effect of the prebuckling displacements, see the Notes. False by default.

    Attributes
    ----------
    values : numpy.ndarray
        Factors of the loads, or of the growing ones after ``hold_loads``: the positive ones in increasing order, then, if there are not enough, negative ones for the reversed load.
    modes : numpy.ndarray
        Modes in the columns, shape (n, k), with ``phi' K phi = 1``. The first component larger than half of the largest one is positive; an imperfection with the other sign can be the worse one.
    prebuckling : Static
        Linear solution for the loads.

    Raises
    ------
    ValueError
        If the load factors are complex, as they can be with loads that follow the shell: then ``flutter`` of the model finds the critical load.

    Notes
    -----
    :math:`(K + \lambda (K_G(d) - K_L)) \phi = 0` with the linear solution :math:`d` and the load stiffness :math:`K_L`. :math:`K_G` contains the stresses only: this is the classical
    linear buckling analysis, which takes the shell as undeformed until it buckles. With ``displacements=True`` it is the whole derivative of the tangent stiffness along :math:`d`. A rotation :math:`\theta`
    before the buckling then adds terms :math:`\lambda \theta A` that couple the deflection and the membrane strain, but not the term :math:`\lambda^2 \theta^2 A` that
    belongs to them and keeps the stiffness positive. Where the load bends the shell, as in a panel with eccentric stiffeners or a wing, the load factors are then far too low. In plates loaded in their plane both agree.
    If the rotations matter, follow the path with :meth:`structiga.Shell.nonlinear`.

    The derivative contains that of the
    prestress: with :math:`s_i = \phi^T \partial K_G / \partial d_i\, \phi` and the adjoint solution :math:`Z^T K \psi = Z^T s`,

    .. math::

        \lambda' = \lambda \left[ \phi^T (K' + \lambda (K_G' - K_L')) \phi + \lambda\, \psi^T (f' - K' d) \right], \qquad \phi^T K \phi = 1 .

    With loads that ``hold_loads`` keeps constant, and their linear solution :math:`d_0`, the problem is

    .. math::

        \left[ K + K_G(d_0) - K_{L0} + \lambda (K_G(d_1) - K_{L1}) \right] \phi = 0

    where :math:`d_1` and :math:`K_{L1}` belong to the growing loads alone. The factor 0 is the state under the constant loads, :math:`\phi` is scaled with the first three terms, and the gradient contains both solutions. `prebuckling` has
    all loads, with the factor 1.

    If the loads that follow the shell are not conservative, :math:`K_L` is not symmetric, and the left factor :math:`\phi` is replaced by the
    left mode :math:`y`, with :math:`y^T K \phi = 1`.
    """

    def __repr__(self):
        return f"Buckling(load factors {_few(self.values)})"

    def __init__(self, shell, k=5, displacements=False):
        _count(k)
        with seldom():
            self.shell, self.prebuckling, self._with = shell, shell.static(), bool(displacements)
        Z = shell.reduction[0]
        d = self.prebuckling.d
        if not np.any(d):
            raise ValueError("the loads cause no displacements, so there is nothing to buckle")
        self._steady, self._grow = self.prebuckling._split()    # the solutions for the constant and for the growing loads
        if self._steady is not None and not np.any(self._grow.d):
            raise ValueError("all loads are constant since hold_loads(), so no load factor can grow: add the loads that grow after it")
        self._K = _prestressed(shell, self.prebuckling.K, self._steady, self._with)
        K, KG = self.prebuckling._Kr if self._steady is None else reduced(Z, self._K), shell.calc_KG(self._grow.d, self._with)
        if self._steady is not None:
            if abs(K - K.T).max() > 1e-9 * abs(K).max():
                raise ValueError("the constant loads follow the shell and are not conservative: their stiffness is not symmetric. Use nonlinear() and its critical points")
            from .postbuckling import _negative
            if _negative(K):
                raise ValueError("the constant loads alone buckle the shell: their own critical factor is below 1. Leave out hold_loads() to see it")
        if shell.follower:
            KG = KG - shell.calc_KL()
        KG = reduced(Z, KG)
        # the load stiffness is not symmetric if the load is not conservative: then the derivatives need the left modes as well
        self._left = KG if shell.follower and abs(KG - KG.T).max() > 1e-9 * abs(KG).max() else None
        m = min(k + 3, K.shape[0] - 2)
        _structsolve()
        known = self.prebuckling._factor.lu if self._steady is None else Factor(sp.csc_matrix(K), pivoting=False)
        lam, V = buckling(K, KG, m, known if self._steady is not None or known.shape == K.shape else None)
        if np.iscomplexobj(lam):
            if np.abs(np.imag(lam)).max() > 1e-8 * np.abs(lam).max():
                raise ValueError(f"complex load factors {lam}: the loads that follow the shell are not conservative; flutter() finds the critical load by the vibrations")
            lam, V = np.real(lam), np.real(V)
        keep = np.isfinite(lam)
        lam, V = lam[keep][:m], V[:, keep][:, :m]
        self._all = self._eig = np.asarray(lam, float)
        self._zero, self._complete = 0.0, len(lam) < k + 3
        self._modes = _modes(shell, V / np.sqrt(np.abs(np.sum(V * (K @ V), 0))))
        self.values, self.modes = self._all[:k], self._modes[:, :k].view(LinearState)

    def _left_mode(self, i):
        """Solution of ``(K + lam KG)' y = 0`` by inverse iteration, scaled to ``y' K phi = 1``."""
        Z = self.shell.reduction[0]
        K = self.prebuckling._Kr if self._steady is None else reduced(Z, self._K)
        lu = _lu((K + self._eig[i] * (1 + 1e-7) * self._left).T)
        y = np.ones(K.shape[0])
        for _ in range(4):
            y = lu.solve(K @ y)
            y /= np.linalg.norm(y)
        q = _lu(Z.T @ Z).solve(Z.T @ self._modes[:, i])
        return Z @ (y / (y @ (K @ q)))

    def _pair(self, i, j, mean=None):
        s, a, b, lam = self.shell, self._modes[:, i], self._modes[:, j], self._eig[i] if mean is None else mean
        if self._left is not None:
            if i != j:
                raise ValueError("the loads that follow the shell are not conservative: gradients of groups of equal load factors are not available")
            a = self._left_mode(i)
        G = gr.d_KG(s, self._grow.d, a, b, self._with)
        g = _d_prestressed(s, self._steady, a, b, self._with) + lam * G + lam * self._grow._propagate(G.d)
        if s.follower:
            g = g - lam * gr.d_KL(s, None, a, b)
        if s._extensions() or any(x._tilts for x in s.shells):
            J = self._K + lam * (s.calc_KG(self._grow.d, self._with) - s.calc_KL())
            g = g + _tilts(s, [(-(J.T @ a), b), (-(J @ b), a)])
        g.d = None
        return g

    def _scale(self, i, g):
        g = g * self._all[i]
        g.value = self._all[i]
        return g


class Nonlinear(Shown):
    r"""Path of nonlinear equilibrium states.

    Parameters
    ----------
    shell : Shell
        Model with loads or prescribed displacements, both multiplied by the load factor.
    method : str
        ``NL_method`` of ``structsolve.Analysis``. ``"NR"`` by default.
    options : dict
        Attributes of ``structsolve.Analysis``.
    mixed : bool, optional
        As in ``Shell.nonlinear``. True by default.
    start : tuple, optional
        State from which an arc length path goes on: free displacements, load factor, and the change of both in the last step. Used by :class:`structiga.postbuckling.Branch`; by default the path starts at the unloaded shell.

    Attributes
    ----------
    load_factors : numpy.ndarray
        Load factors of the converged steps.
    d : numpy.ndarray
        Displacements of the control points of the converged steps, shape (n_steps, n).
    tangents : int
        Number of tangent matrices that were assembled.
    returns : int
        How often an arc-length step was taken back and repeated with half the length, because it turned sharply against the last one: a long step can end on another branch. Not counted in paths with contact, which are not checked, and in load control.
    analysis : structsolve.Analysis
        The object that ran the analysis.

    Raises
    ------
    ValueError
        If an option is unknown or the supports leave rigid motions free.
    RuntimeError
        If no step converged, or load control did not reach the final load factor.

    Warns
    -----
    RuntimeWarning
        If the forces of a step are out of balance by more than 1e-4 of the largest force, or if load control probably jumped past a limit point.

    Notes
    -----
    Loads that ``hold_loads`` keeps constant act before the others: the first state of the path is that under them alone, with the load factor 0, and :math:`f_{int}` below stands for the internal forces less these loads.

    The residual is :math:`R(q, \lambda) = Z^T (f_{int}(d) - \lambda f_{ext}(d))` with :math:`d = Z q + \lambda d_0`, and its Jacobian
    :math:`Z^T (K_T - \lambda K_L) Z` is exact, so that Newton's method converges quadratically near the solution. In very thin shells it needs many
    iterations before that, because a correction along a tangent stretches a rotating surface; ``too_slow_TOL=-1e9`` with a large ``maxNumIter`` lets it
    go on. The default of ``relTOL`` is 1e-7 here, above the rounding error of the membrane forces of thin shells, and 1e-11 with prescribed displacements.

    With ``mixed`` the geometric part of the tangent uses the resultants of the linearised strains :math:`e(d_{k-1}) + e'(d_{k-1}) (d_k - d_{k-1})`
    in place of :math:`e(d_k)`. These are the stresses that a Newton step gives if the stresses at the integration points are unknowns too, which are then eliminated
    point by point [1]_. Both tangents agree in the limit, and :math:`R` is the same.

    For a function :math:`J = l \cdot d` at a fixed load factor,

    .. math::

        \frac{\partial J}{\partial P} = -\psi^T \left(\frac{\partial f_{int}}{\partial P} - \lambda \frac{\partial f_{ext}}{\partial P}\right), \qquad
        Z^T (K_T - \lambda K_L)^T Z\, \mu = Z^T l, \quad \psi = Z \mu .

    Load control cannot follow a path past a limit point. Newton's method then fails or, more often with ``mixed``, finds an equilibrium state far away. Such a jump
    is reported if the displacements of a step grow more than twice as fast as the tangents at both of its ends allow. The report is a warning, since a very soft
    stretch of a stable path inside one step looks the same, and jumps that end nearby can be missed. The limit point can belong to the mesh: if it is coarse, repeat with a finer one.

    At a limit point the Jacobian is singular and the state has no derivative at a fixed load.

    References
    ----------
    .. [1] D. Magisano, L. Leonetti and G. Garcea, "How to improve efficiency and robustness of the Newton method in geometrically non-linear structural problem
       discretized via displacement-based finite elements", *Computer Methods in Applied Mechanics and Engineering* 313 (2017) 986-1005.
       doi:10.1016/j.cma.2016.10.023
    """

    __getattr__ = pointing({**_AT, "u": "the vectors of all steps are the rows of the member d"})                      # only for names that do not exist

    def __repr__(self):
        return f"{type(self).__name__}({len(self.load_factors)} states, load factors {_few(self.load_factors)})"

    def __init__(self, shell, method="NR", options=None, mixed=True, start=None):
        _supported(shell)
        if any(c.body.loose is not None for c in shell._slides() if c.body is not None):
            raise ValueError("a free rigid body needs its inertia: use transient()")
        if shell._rubs():
            raise ValueError("a contact has friction, and the forces depend on the way of the loads: use quasistatic()")
        self.shell, self._start, self._kept, self._held = shell, start, None, start is None and shell._holds       # _held: the path begins with the state under the constant loads
        self._bodies = [c for c in shell._slides() if c.body is not None and c.body.moves]
        if self._bodies and (method not in ("NR", "stabilized_NR") or start is not None):
            raise ValueError("the load factor moves a rigid body: only load control, method='NR', can follow it")
        self._levels = [c.level for c in shell._contacts]
        self._follow(method, options, mixed, start)
        if not shell._contacts:
            return
        errors = None
        for _ in range(4):                                      # the watched points of the contacts
            errors = self._judge()
            if start is not None or not refine(shell, errors, self._states(), STATIC):  # a path from a given state must keep the points for which it is one
                break
            before = dict(self.__dict__)
            try:
                if not self._correct(method):
                    self._follow(method, options, mixed, start)
            except RuntimeError:
                self.__dict__ = before
                for c, x in zip(shell._contacts, self._levels):
                    c.use(*x)
                break
        for c in shell._contacts:
            for d in self._states():
                c.check(d)
        for c in self._bodies:
            c.release()
        tell(shell, errors, STATIC, 5)

    def _correct(self, method):
        """Bring the states of the path to equilibrium after the watched points of the contacts have changed, each from where it is, by Newton's method at its load factor. Returns False, and changes nothing, if the
        states are not determined by the loads alone (sliding contacts remember their sides, other methods choose the load factors) or if one of them does not converge or moves far: then the path has to be followed again."""
        s = self.shell
        if method != "NR" or s._slides() or self.analysis.stop_criterion is not None:
            return False
        Z, d0 = s.reduction
        new, free, top = [], [], max(np.linalg.norm(q) for q in self._free)
        least = max(1e-2 * self.analysis.relTOL, 1e-11)
        for q0, lam in zip(self._free, self.load_factors):
            def out(q, lam=lam):
                d = Z @ q + lam * d0
                inner = s._inner_force(d)
                return d, Z.T @ (lam * s.calc_fext(d) - inner)
            q = q0.copy()
            d, r = out(q)
            size, scale = np.linalg.norm(r), np.linalg.norm(Z.T @ (lam * s.calc_fext(d) - (s.calc_K0() @ (lam * d0) if np.any(d0) else 0.0)))
            if Z.shape[1] > condensed.MANY and not s.follower and not s._holds:
                try:
                    def ratio(d, lam=lam, scale=scale):
                        x = Z.T @ (lam * s.calc_fext(d) - s._inner_force(d))
                        return x, np.linalg.norm(x) / (self.analysis.relTOL * scale)
                    d, x, n = balance(s, Z, d, ratio, self._bare_tangent)
                    self.tangents += n
                    q, size = q + x, np.linalg.norm(ratio(d)[0])
                except Lost:
                    pass
            for _ in range(12):
                if size <= (self.analysis.relTOL if q is not q0 and size < 1e-1 * self.analysis.relTOL * scale else least) * scale:
                    break
                K = s._inner_tangent(d)
                self.tangents += 1
                step = _lu(reduced(Z, K - lam * s.calc_KL(d) if s.follower else K)).solve(r)
                for part in (1.0, 0.5, 0.25, 0.125):
                    d_new, r_new = out(q + part * step)
                    if np.linalg.norm(r_new) < size:
                        break
                else:
                    break
                q, d, r, size = q + part * step, d_new, r_new, np.linalg.norm(r_new)
            if not size <= self.analysis.relTOL * scale or np.linalg.norm(q - q0) > 0.2 * top:
                return False
            new.append(d)
            free.append(q)
        self.d, self._free, self._kept, self._levels = np.array(new), free, None, [c.level for c in s._contacts]
        self.analysis.cs = [q.copy() for q in free]
        return True

    def _carry(self, lam):
        """Move the bodies to where they are at a load factor."""
        for c in self._bodies:
            p = c.body._pose(lam)
            c.place(p, p)

    def _states(self):
        for d, lam in zip(self.d, self.load_factors):
            self._carry(lam)
            yield d

    def _fixed(self, what):
        if self._bodies:
            raise ValueError(f"{what}: not possible with a rigid body that moves with the load factor")

    def _judge(self):
        """Errors of the contacts by their points, the largest of the state with the largest pressures and, if it has few points across a zone, the last."""
        self._errors = {}
        press = [pressed(self.shell, d) for d in self._states()]
        i, last = int(np.argmax(press)), len(self.d) - 1        # the bodies are now where they are at the last step
        return worst([self._error_at(k) for k in ([i, last] if i != last and coarse(self.shell, self.d[last]) else [i])], STATIC)

    def _error_at(self, i):
        i %= len(self.d)
        if i not in self._errors:
            self._carry(self.load_factors[i])
            self._errors[i] = state_errors(self.shell, self.d[i], self.load_factors[i])
        return self._errors[i]

    @own_points
    def contact_results(self, i=-1):
        """Pressures and gaps of the contacts at a step.

        Parameters
        ----------
        i : int, optional
            Number of the step, the last by default.

        Returns
        -------
        list of dict
            As from ``contact_results`` of the model, and with ``error``, the estimated error by the distance of the watched points relative to the force or to the largest displacement, see :mod:`structiga.resolution`.
        """
        self._carry(self.load_factors[i])
        r = [c.results(self.d[i]) for c in self.shell._contacts]
        for x, e in zip(r, self._error_at(i)):
            x["error"] = e["error"]
        return r

    def _follow(self, method, options, mixed, start):
        shell = self.shell
        self._levels = [c.level for c in shell._contacts]
        slides, accepted, self.tangents = shell._slides(), [0], 0
        self._kept = None                                       # start: free displacements and load factor of a state from which the path goes on, and the last step that led to it
        Z, d0 = shell.reduction
        ref = shell.calc_fext()
        q0 = self._begin(mixed) if start is None else 0.0       # the solver counts the free displacements from the state under the constant loads, where the residual without growing loads is zero
        full = lambda c, lbd: Z @ (c + q0) + lbd * d0
        zero = sp.csr_matrix((Z.shape[1],) * 2)
        last = {}
        least = 1e-14 * np.abs(shell.calc_K0().diagonal()).max() * max(np.ptp(x.patch.P.reshape(-1, 3), 0).max() for x in shell.shells) if self._bodies else 0.0

        def follow():
            if slides and len(an.cs) != accepted[0]:            # the sides of the shells on which the points are, from the last state of the path
                accepted[0] = len(an.cs)
                for x in slides:
                    if not x.follows(full(an.cs[-1], an.increments[-1])):
                        raise RuntimeError("a shell in contact with itself moves too far in a step to see what it passes: use a smaller initialInc and maxInc, or quasistatic()")
                    x.accept(full(an.cs[-1], an.increments[-1]), x.slip0)

        def calc_fint(c, silent=False, inc=1.0):
            d = full(c, inc)
            follow()
            self._carry(inc)
            r = shell._inner_force(d)
            if self._bodies:                                    # a body may be the only load: then its force is what to compare with
                f = np.zeros(shell.n)
                for x in shell._contacts:
                    x.points.add_force(d, f)
                an.absTOL = max(least, 1e-8 * np.abs(f).max())
            if shell.follower:                                  # the loads change with the displacements: their change belongs to the left side
                r = r - inc * (shell.calc_fext(d) - ref)
            return Z.T @ r

        def calc_kC(c=None, NLgeom=False, silent=False, inc=1.0):
            if not NLgeom or c is None:
                return reduced(Z, shell._inner_tangent(full(np.zeros(Z.shape[1]), 0.0)) if self._held else shell.calc_K0())
            d = full(c, inc)
            # the previous iterate of the same step; none at a converged state, where a step starts and where the stresses are known
            known = not np.any(c) or (len(an.cs) and np.array_equal(c, an.cs[-1])) or (start is not None and np.array_equal(c, start[0]))
            self._carry(inc)
            self.tangents += 1
            K = shell._inner_tangent(d, None if known or not mixed or "d" not in last else last["d"])
            last["d"] = d
            if shell.follower:
                K = K - inc * shell.calc_KL(d)
            last.update(c=np.array(c), inc=inc, K=K)
            return reduced(Z, K)

        def calc_kG(c=None, NLgeom=False, silent=False):
            return zero

        if np.any(d0):
            def calc_fext(inc=1.0, silent=False, c=None, lbd=None):
                if c is None:
                    return inc * (Z.T @ ref)
                lbd = 0.0 if lbd is None else lbd
                if not last or last["inc"] != lbd or not np.array_equal(last["c"], c):
                    calc_kC(c, True, inc=lbd)
                return inc * (Z.T @ (shell.calc_fext(full(c, lbd)) - last["K"] @ d0))
        elif shell.follower:
            def calc_fext(inc=1.0, silent=False, c=None):
                return inc * (Z.T @ (ref if c is None else shell.calc_fext(full(c, 0.0))))
        else:
            def calc_fext(inc=1.0, silent=False):
                return inc * (Z.T @ ref)

        an = _structsolve().Analysis(calc_fext, calc_fint, calc_kC, calc_kG)
        if method not in METHODS:
            raise ValueError(f"method {method!r}: use one of {METHODS}")
        an.NL_method = method
        # below 1e-8 lies the rounding of the membrane forces of thin shells; a prescribed displacement enlarges the reference
        # force of the criterion by the ratio of membrane and bending stiffness, so it needs a smaller number
        an.relTOL = 1e-11 if np.any(d0) else 1e-7
        if not np.any(d0) and np.abs(Z.T @ ref).max() <= 1e-9 * np.abs(ref).max():
            an.absTOL = 1e-9 * np.abs(ref).max()                # the supports take the whole load, as in a held plate that is heated: no free force is left to compare with
        if self._held:                                          # beside large constant loads the first growing ones are small, and rounding is that of all
            an.absTOL = max(1e-9 * np.abs(shell._held_force()).max(), an.absTOL or 0.0)
        an.line_search = bool(shell._contacts)                  # full steps wander about while points of a contact close and open; whether they arrive is then a matter of rounding
        for k, v in (options or {}).items():
            if not hasattr(an, k):
                raise ValueError(f"unknown option {k!r} of structsolve.Analysis: the first step is initialInc (a part of the load), the largest maxInc, the smallest minInc, the iterations in a step maxNumIter, the tolerance relTOL; the arc length methods have maxArcLength")
            if k == "control_vector":
                v = Z.T @ np.asarray(v, float)
            setattr(an, k, v)
        if start is not None:                                   # as if the step from the branch point had been made by the solver
            q, lam, dq, dl = start
            u = _lu(reduced(Z, shell.calc_K0())).solve(Z.T @ (ref - shell.calc_K0() @ d0))
            size = float(np.sqrt(dq @ dq / (u @ u) + dl**2))
            an.restart_state = dict(method=method.removeprefix("arc_length_"), c=q, lbd=float(lam), dc_last=dq, dlbd_last=float(dl), arc_length=size, arc_length_last=size,
                                    max_arc_length_inc=float((options or {}).get("maxInc", 10 * size)), total_arc_length=0.0, s_tan_prev=1.0, dq_first=None, dq_prev=None, gdc_sign=1.0, ctrl_sign=1.0, switches_left=0, step_num=2)
            an.minInc = float((options or {}).get("minInc", 1e-6 * size))
        for x in slides:
            x.accept(np.zeros(shell.n), 0 * x.slip0)
        opt = self._options = options or {}
        with fast_solver():
            if not (method == "NR" and start is None and shell._contacts and Z.shape[1] > condensed.MANY and not shell.follower and not shell._holds and an.absTOL is None and set(opt) <= {"initialInc", "maxInc", "minInc", "relTOL", "line_search"} and self._condensed(an, mixed)):
                if method.startswith("arc_length") and not shell._contacts and not self._bodies:
                    self._followed(an, method.removeprefix("arc_length_"), start, full, Z, d0, ref, q0)
                else:
                    an.static(NLgeom=True, silent=True)
        follow()                                                # also the last step, after which the solver asks for no more forces
        solid = [c for c in shell._contacts if c.body is not None]
        if solid and len(an.cs):
            states = [(0.0, np.zeros(shell.n))] * (start is None) + [(lam, full(c, lam)) for lam, c in zip(an.increments, an.cs)]
            for k, (lam, d) in enumerate(states):
                self._carry(lam)
                now = [_faces_from(c, d) for c in solid]
                for c, x, y in zip(solid, now if k == 0 else before, now):
                    message = _passed(c, x, y)
                    if message:
                        raise RuntimeError(f"{message}, between the load factors {states[k - 1][0]:.4g} and {lam:.4g}: use a smaller initialInc and maxInc, or quasistatic(), which shortens its steps")
                before = now
        for x in slides:
            x.release()
        if start is not None:                                   # the state itself is the first of the path
            an.increments.insert(0, float(lam)), an.cs.insert(0, np.array(q))
        elif self._held:
            an.increments.insert(0, 0.0), an.cs.insert(0, np.zeros(Z.shape[1]))
        self.analysis = an
        self.load_factors, self._free = np.array(an.increments, float), [np.array(c) + q0 for c in an.cs]
        if len(self.load_factors) <= self._held:
            raise RuntimeError("no step converged: try a smaller initialInc")
        self.d = np.array([full(c, l) for c, l in zip(an.cs, self.load_factors)])
        worst = max(range(len(self.d)), key=self.residual)
        if self.residual(worst) > 1e-4 and self._balance(worst)[0] > least * np.sqrt(shell.n):          # not where a moving body has hardly touched and only rounding is left
            warnings.warn(f"step {worst} at the load factor {self.load_factors[worst]:.6g} has a relative residual of {self.residual(worst):.2g}: reduce relTOL", RuntimeWarning, stacklevel=3)
        if method in ("NR", "stabilized_NR") and an.stop_criterion is None and abs(self.load_factors[-1] - an.final_load_factor) > 1e-9:
            on = "" if opt.get("too_slow_TOL", 0) <= -1e8 and opt.get("maxNumIter", 0) >= 80 else "let the iterations go on with too_slow_TOL=-1e9, maxNumIter=80, or "      # not what was tried already
            raise RuntimeError(f"load control stopped at the load factor {self.load_factors[-1]:.6g} of {an.final_load_factor}: there may be a limit point, "
                               f"use method='arc_length_crisfield'; if the load has no limit, {on}try mixed={not mixed}" + ("; or the shear stiffness cannot carry the load" if any(x.theory == "shear" for x in shell.shells) else ""))
        if method in ("NR", "stabilized_NR"):
            for i in self._jumps():
                warnings.warn(f"the shell probably jumped to another equilibrium path between the load factors {self.load_factors[i - 1] if i else 0.0:.6g} and "
                              f"{self.load_factors[i]:.6g} (snap-through past a limit point): use method='arc_length_crisfield' to find the limit load; a coarse mesh can have a limit point that a finer mesh does not have", RuntimeWarning, stacklevel=3)

    @property
    def _from_zero(self):
        """Whether the path starts at the unloaded shell, which is not among its states."""
        return self._start is None and not self._held

    def _begin(self, mixed):
        """Free displacements under the constant loads, by a path of their own."""
        s = self.shell
        if not s._holds:
            return 0.0
        s._no_way("constant loads on a nonlinear path")
        with s._constant():
            for m in (mixed, not mixed):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", RuntimeWarning)          # a jump on the way would give another path
                        path = Nonlinear(s, "NR", {}, m)
                    break
                except (RuntimeError, RuntimeWarning) as e:
                    why = e
            else:
                raise RuntimeError(f"no equilibrium under the constant loads alone was found from the unloaded shell, before any growing load: {why}")
        self.tangents += path.tangents
        Z, q = s.reduction[0], path._free[-1]
        for _ in range(3):                                      # to rounding: this error would stay in all states of the path
            q = q - _lu(reduced(Z, s._inner_tangent(Z @ q))).solve(Z.T @ s._inner_force(Z @ q))
        return q

    TURN, BACK = 0.8, 5                                         # cosine between steps, and how often a step is halved

    def _followed(self, an, method, start, full, Z, d0, ref, base):
        """Arc-length path that goes back where a step leaves it: a long step can end on another branch. Such a step turns sharply against the last one; on a smooth path the angle falls with the length of the step, so the step is repeated with half
        the length until it does. If no halving helps, the turn lies in the last accepted step: `_bends` looks whether that step cut a bend, and there is a warning if it did not. A first step that passes a critical point is halved as well: there is no step
        before it that could tell a jump. The sign of the determinant is not asked:
        it changes at every branch point that is passed rightly."""
        s, user = self.shell, an.stop_criterion
        dead = not s._turns and not s._holds and not np.any(d0) and not any(x._heated() for x in s.shells)
        q0, l0 = (np.zeros(Z.shape[1]), 0.0) if start is None else (np.array(start[0]), float(start[1]))
        C, L, first = [q0], [l0], None if start is None else (np.array(start[2]), float(start[3]))        # accepted states, and the step before the first of them
        self.returns, tries, state = 0, 0, {}
        u = None

        def steps(c, l):
            last = (C[-1] - C[-2], L[-1] - L[-2]) if len(C) > 1 else first
            return last, (c - C[-1], l - L[-1])

        def left(c, l):
            last, (dc, dl) = steps(c, l)
            if last is None and dead and start is None and not s._contacts and self._unstable(Z, full(c, l), l):
                return True                                     # a shell without stress is stable
            if last is not None:                                # of displacements, not of the free unknowns, whose scale is arbitrary
                a, b = Z @ dc, Z @ last[0]
                if a @ b < self.TURN * np.linalg.norm(a) * np.linalg.norm(b):
                    return True
            return False

        def stop(an):
            nonlocal tries
            c, l = np.array(an.cs[-1]), float(an.increments[-1])
            if self.BACK and left(c, l):
                if tries < self.BACK:
                    state["bad"] = c, l
                    return True
                if len(C) < 2 and first is None:
                    warnings.warn(f"the first step passes a critical point, also after it was halved {self.BACK} times: the shell is not stable at the load factor {l:.6g}. Start with a smaller initialInc", stacklevel=2)
                elif s._contacts or not self._bends(Z, ref, d0, [x + base for x in (*C[-3:], c)], L[-3:] + [l]):
                    warnings.warn(f"the path turns sharply between the load factors {L[-1]:.6g} and {l:.6g} also after its step was halved {self.BACK} times: it has a corner there, or the solver went to another path. Compare with a smaller maxArcLength or maxInc", stacklevel=2)
            tries = 0
            C.append(c), L.append(l)
            if user is None:
                return False
            own, an.cs, an.increments = (an.cs, an.increments), C[1:], L[1:]
            try:
                return user(an)
            finally:
                an.cs, an.increments = own
        an.stop_criterion = stop
        begin, limit = an.initialInc, None
        try:
            while True:
                state.clear()
                n = len(C)
                an.static(NLgeom=True, silent=True)
                if "bad" not in state:                          # the solver may add the state at the last load factor without asking
                    C[n:], L[n:] = [np.array(c) for c in an.cs], [float(l) for l in an.increments]
                    break
                tries, self.returns = tries + 1, self.returns + 1
                last, (dc, dl) = steps(*state["bad"])
                if u is None:
                    K = s.calc_K0()
                    u = _lu(reduced(Z, K)).solve(Z.T @ (ref - K @ d0))
                    limit = float((self._options or {}).get("maxInc", 1e30))
                if last is None:                                # the first step of all
                    begin = an.initialInc = begin / 2
                    continue
                size = lambda x, y: float(np.sqrt(x @ x / (u @ u) + y**2))
                an.restart_state = dict(method=method, c=C[-1], lbd=L[-1], dc_last=last[0], dlbd_last=float(last[1]), arc_length=size(dc, dl) / 2, arc_length_last=size(*last), max_arc_length_inc=max(limit, size(*last)),
                                        total_arc_length=0.0, s_tan_prev=1.0, dq_first=None, dq_prev=None, gdc_sign=1.0, ctrl_sign=1.0, switches_left=0, step_num=2)
        finally:
            an.stop_criterion = user
        an.cs, an.increments = C[1:], L[1:]

    def _unstable(self, Z, d, lam):
        """Whether the tangent stiffness of a state has negative eigenvalues."""
        from .postbuckling import _negative
        try:
            return _negative(reduced(Z, self._tangent(d, lam))) > 0
        except (RuntimeError, ValueError):                      # not known: on a critical point
            return False

    def _bends(self, Z, ref, d0, C, L, most=10):
        """Whether the last states of a path lie on one curve, although it turns sharply there. More states are put between them where the path turns most, on the plane through the middle of the chord, until no angle is above the limit. Between
        two branches there is none on the way, or the angle stays."""
        s, C, L = self.shell, list(C), list(L)
        for _ in range(most):
            v = [Z @ (b - a) for a, b in zip(C[:-1], C[1:])]
            size = [np.linalg.norm(x) for x in v]
            turn = [a @ b / m / n for a, b, m, n in zip(v[:-1], v[1:], size[:-1], size[1:])]
            i = int(np.argmin(turn))
            if turn[i] >= self.TURN:
                return True
            i += size[i + 1] > size[i]                          # the longer one of the two chords at the turn
            n, c, l = Z.T @ v[i], (C[i] + C[i + 1]) / 2, (L[i] + L[i + 1]) / 2
            middle, last = c, np.inf
            for _ in range(12):
                d = Z @ c + l * d0
                r = Z.T @ (l * s.calc_fext(d) - s._inner_force(d))
                try:
                    x = _lu(reduced(Z, self._tangent(d, l))).solve(np.stack([r, Z.T @ (ref - s._inner_tangent(d) @ d0 if np.any(d0) else ref)], 1))
                except RuntimeError:
                    return False
                dl = (n @ (middle - c) - n @ x[:, 0]) / (n @ x[:, 1])
                dc = x[:, 0] + dl * x[:, 1]
                c, l, last = c + dc, l + dl, np.linalg.norm(Z @ dc)
                if not last < 1e3 * size[i] or last < 1e-7 * size[i]:
                    break
            if not last < 1e-7 * size[i] or np.linalg.norm(Z @ (c - middle)) > size[i]:
                return False
            C.insert(i + 1, c), L.insert(i + 1, l)
        return False

    def _bare_tangent(self, d, before):
        return self.shell._tangent(d, before)

    def _condensed(self, an, mixed):
        """Load control with the steps of ``structsolve``, but with the equilibrium of every step from :mod:`structiga.condensed`. False if one is not found: then the whole path is left to ``structsolve``."""
        s, (Z, d0) = self.shell, self.shell.reduction
        fext, held, slides = s.calc_fext(), np.any(d0), s._slides()
        size, c, d = np.linalg.norm(Z.T @ fext), np.zeros(Z.shape[1]), np.zeros(s.n)
        if held:
            size = max(size, np.linalg.norm(Z.T @ (s.calc_K0() @ d0)))
        lam, inc, an.cs, an.increments, keep = 0.0, min(an.initialInc, 1.0), [], [], {}

        def out(d):
            f = s._inner_force(d)
            r = Z.T @ (lam * fext - f)
            e = np.linalg.norm(r) / max(an.relTOL * lam * size, 1e-300)
            if self._bodies:                                    # a body may be the only load
                g = np.zeros(s.n)
                for x in s._contacts:
                    x.points.add_force(d, g)
                e = min(e, np.abs(r).max() / max(1e-8 * np.abs(g).max(), 1e-300))
            return r, e

        def tangent(d, before):
            return self._bare_tangent(d, before if mixed else None)
        try:
            while lam < 1.0:
                old, lam = lam, 1.0 if lam + inc >= 1.0 - max(an.minInc, 1e-12) else lam + inc
                self._carry(lam)
                d, x, n = balance(s, Z, d, out, tangent, (lam - old) * d0 if held else None, keep)
                c, self.tangents, inc = c + x, self.tangents + n, min(1.1111 * inc, an.maxInc)
                for k in slides:                                # the sides of the shells on which the points are, from the last state of the path
                    if not k.follows(d):
                        raise Lost
                    k.accept(d, k.slip0)
                an.cs.append(c), an.increments.append(lam)
        except (Lost, RuntimeError, ValueError, np.linalg.LinAlgError):
            an.cs, an.increments, self.tangents = [], [], 0
            for k in slides:
                k.accept(np.zeros(s.n), 0 * k.slip0)
            return False
        return True

    def _rate(self, d, lam):
        """Derivative of the free displacements with respect to the load factor at an equilibrium state."""
        s, (Z, d0) = self.shell, self.shell.reduction
        J, q = self._tangent(d, lam), s.calc_fext(d)
        if self._bodies:                                        # the forces change with the place of the bodies
            f, e = [], 1e-6
            for x in (lam + e, lam - e):
                self._carry(x)
                f.append(s._inner_force(d))
            self._carry(lam)
            q = q - (f[0] - f[1]) / (2 * e)
        return _lu(reduced(Z, J)).solve(Z.T @ (q - J @ d0))

    def _jumps(self):
        """Steps of load control over which the displacements grow more than twice as fast as the tangents at both ends allow: the path between them is not the one followed."""
        Z, d0 = self.shell.reduction
        lam, d, q = self.load_factors, self.d, np.array(self._free)
        if self._from_zero:
            lam, d, q = np.r_[0.0, lam], np.vstack([np.zeros(len(d0)), d]), np.vstack([np.zeros(Z.shape[1]), q])
        v = [np.linalg.norm(q[i + 1] - q[i]) / abs(lam[i + 1] - lam[i]) for i in range(len(lam) - 1)]
        r = []
        for i, w in enumerate(v):                                           # tangents only at suspicious steps
            if (i and w < 1.2 * v[i - 1]) or (i + 1 < len(v) and w < 1.2 * v[i + 1]):
                continue
            c = (q[i + 1] - q[i]) / (lam[i + 1] - lam[i])
            if c @ c > 2 * max(abs(c @ self._rate(d[k], lam[k])) for k in (i, i + 1)):
                r.append(i)
        return r if self._from_zero else [i + 1 for i in r]

    def _jacobian(self, i):
        return self._tangent(self.d[i], self.load_factors[i])

    def _tangent(self, d, lam):
        """Tangent stiffness with that of the loads; the last one is kept, as several gradients follow each other at one state."""
        s = self.shell
        self._carry(lam)
        key = s._state(), float(lam), np.array(d)
        if self._kept is None or self._kept[0][:2] != key[:2] or not np.array_equal(self._kept[0][2], key[2]):
            J = s._inner_tangent(d) if np.any(d) or s._contacts or s._holds else s.calc_K0()
            self._kept = key, J - lam * s.calc_KL(d) if s.follower else J
        return self._kept[1]

    def support_force(self, i=-1, where=None, about=(0.0, 0.0, 0.0)):
        """Total force and moment that the supports give to the shell at a step.

        Parameters
        ----------
        i : int, optional
            Number of the step, the last by default.
        where : callable, optional
            Rule for a part of the supports: it takes places (m, 3) of the undeformed model and gives True or False for each, as ``lambda x: x[:, 0] < 0.5``. All supports by default. The places are the control points and the points of the supports along curves; a clamp also holds the second row of control
            points beside the edge, so let the rule reach some way into the shell.
        about : array_like, optional
            Point (x, y, z) of the moment, the origin by default.

        Returns
        -------
        dict
            ``force`` and ``moment``, three components each: those of ``fix``, ``clamp``, ``symmetry``, springs and supports along curves. With foundations and contacts, whose forces ``foundation_results`` and ``contact_results`` give, they balance the loads.

        Raises
        ------
        ValueError
            If the rule chooses no place, or gives something else than True or False for each.
        """
        self._carry(self.load_factors[i])
        d = np.asarray(self.d[i])
        r = self.shell._inner_force(d) - self.load_factors[i] * self.shell.calc_fext(d)
        return self.shell._support_force(r, d, float(self.load_factors[i]), where, about, True)

    @own_points
    def residual(self, i=-1):
        """Relative residual of a step.

        Parameters
        ----------
        i : int, optional
            Number of the step, the last by default.

        Returns
        -------
        float
            Norm of the residual on the free displacements, divided by the largest of the norms of the internal and external force, and of the force of a contact with moving bodies.
        """
        r, size = self._balance(i)
        return r / size

    def _balance(self, i):
        """Norms of the residual of a step and of the forces to compare it with."""
        Z = self.shell.reduction[0]
        self._carry(self.load_factors[i])
        a, b, s = self.shell._inner_force(self.d[i]), self.load_factors[i] * self.shell.calc_fext(self.d[i]), 1.0
        if any(x.trimmed for x in self.shell.shells):           # the unknowns of a trimmed model are scaled, and so are the forces
            k = self.shell.calc_K0().diagonal()
            s = np.where(k > 0, 1 / np.sqrt(np.where(k > 0, k, 1)), 0)
        f = np.zeros(self.shell.n)
        if self._bodies:                                        # a moving body may be the only load: its force and that of the shell cancel in a
            for x in self.shell._contacts:
                x.points.add_force(np.asarray(self.d[i]), f)
        return float(np.linalg.norm(Z.T @ (a - b))), float(max(*(np.linalg.norm(s * x) for x in (a, b, f)), 1e-300))

    @own_points
    def gradient(self, l, i=-1):
        """Derivative of a linear function of the displacements at a fixed load factor.

        Parameters
        ----------
        l : array_like
            Coefficients at the control points, shape (n,), which do not depend on the geometry.
        i : int, optional
            Number of the step, the last by default.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of ``l . d``.

        Raises
        ------
        ValueError
            If the step is at a limit or bifurcation point.
        """
        s = self.shell
        Z = s.reduction[0]
        l, full = np.asarray(l, float), self._jacobian(i)
        J = sp.csc_matrix(Z.T @ full @ Z)
        K0 = sp.csc_matrix(reduced(Z, s.calc_K0()))
        lu = _lu(J)
        # smallest eigenvalue of J relative to the linear stiffness, by some inverse iterations
        x = np.random.default_rng(0).standard_normal(J.shape[0])
        for _ in range(12):
            x = lu.solve(K0 @ x)
            x /= np.sqrt(x @ (K0 @ x))
        if not abs(x @ (J @ x)) > 1e-7:
            raise ValueError(f"the tangent stiffness is singular at the load factor {self.load_factors[i]:.6g} (limit or bifurcation point): the state has no derivative at a fixed load")
        psi, lam = Z @ lu.solve(Z.T @ l, "T"), float(self.load_factors[i])
        g = lam * gr.d_fext(s, psi, self.d[i]) - gr.d_inner(s, self.d[i], psi)
        t = _tilts(s, [(lam * s.calc_fext(self.d[i]) - s._inner_force(self.d[i]), psi), (l - full.T @ psi, self.d[i])])
        g = g if t is None else g - t
        g.value, g.d = float(np.dot(l, self.d[i])), None
        return g

    @own_points
    def displacement_gradient(self, uv, direction, i=-1, shell=None):
        """Derivative of the displacement of a point at a fixed load factor.

        Parameters
        ----------
        uv : tuple of float
            Parameters (u, v) of the point, or its position (x, y, z) in space.
        direction : array_like
            Direction of the displacement, shape (3,), or ``"x"``, ``"y"``, ``"z"``.
        i : int, optional
            Number of the step, the last by default.
        shell : int or str, optional
            Number of the shell of a structure, or the tag of its face. By default the first for parameters (u, v), and for a position the one that is there.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative of ``direction . u(uv)``, for a point that keeps its parameters (u, v), or its position (x, y, z), when the design changes, see :meth:`structiga.Shell.locate`. Its `value` is the displacement.
        """
        step = _Step(self, i)
        return _point_gradient(step, uv, direction, self.d[i], shell)

    @own_points
    def measure_value(self, measure, uv=None, i=-1, shell=None, how="pnorm", parameter=None):
        """Value of :meth:`measure_gradient` alone, without the solution of an adjoint equation.

        Parameters
        ----------
        measure : structiga.measures.Measure
            What is measured.
        uv, i, shell, how, parameter : optional
            As in :meth:`measure_gradient`.

        Returns
        -------
        float
            The value.
        """
        return _measure(self.shell, measure, self.d[i], uv, shell, how, parameter, False, True, self.load_factors[i])

    @own_points
    def measure_gradient(self, measure, uv=None, i=-1, shell=None, how="pnorm", parameter=None):
        """Value and derivative of a strain, resultant, stress or failure index at a fixed load factor.

        Parameters
        ----------
        measure : structiga.measures.Measure
            What is measured.
        uv : array_like, optional
            Points of one shell: parameters (u, v), shape (m, 2), or positions (x, y, z), shape (m, 3). By default all quadrature points.
        i : int, optional
            Number of the step, the last by default.
        shell : int or list of int, optional
            Number of the shell of a structure, or several. By default all shells.
        how, parameter : optional
            As in :meth:`Static.measure_gradient`.

        Returns
        -------
        structiga.gradients.ShapeGradient
            As from :meth:`Static.measure_gradient`, for the exact strains.
        """
        g = _measure(self.shell, measure, self.d[i], uv, shell, how, parameter, False, False, self.load_factors[i])
        v, e = g.value, self.gradient(g.d, i) + g
        e.value, e.d = v, None
        return e

    @own_points
    def strength(self, criterion, i=-1, how="pnorm", parameter=None, shell=None):
        """Largest failure index, reserve factor, and a smooth bound with gradients.

        Parameters
        ----------
        criterion : structiga.measures.Measure
            For example :func:`structiga.strength.tsai_wu`.
        i : int, optional
            Number of the step, the last by default.
        how : str, optional
            Smooth bound: ``"pnorm"``, the default, or ``"ks"``.
        parameter : float, optional
            Its exponent, 20 by default, or factor, 50 by default.
        shell : int or list of int, optional
            Shells that are checked. By default all.

        Returns
        -------
        structiga.strength.Strength
            Index, place and bound.
        """
        from .strength import Strength
        return Strength(self, criterion, i, how, parameter, shell)

    @own_points
    def first_failure(self, criterion, how="largest", parameter=None, shell=None):
        """Load factor at which the path first reaches the failure index 1.

        Parameters
        ----------
        criterion : structiga.measures.Measure
            For example :func:`structiga.strength.hashin`.
        how : str, optional
            ``"largest"``, the default, for the largest index itself; ``"pnorm"`` or ``"ks"`` for its smooth bound.
        parameter, shell : optional
            As in :meth:`strength`.

        Returns
        -------
        structiga.strength.FirstFailure
            Load factor, state and gradient.
        """
        from .strength import FirstFailure
        self._fixed("first_failure")
        return FirstFailure(self, criterion, how, parameter, shell)

    @own_points
    def critical_points(self, most=None, last=None):
        """Limit points and branch points on the path, told from each other and found exactly.

        Parameters
        ----------
        most : int, optional
            Stop after so many points. By default all.
        last : int, optional
            Number of the last step that is looked at. By default all.

        Returns
        -------
        list
            See :func:`structiga.postbuckling.critical_points`.
        """
        from .postbuckling import critical_points
        self._fixed("critical points")
        return critical_points(self, most, last)

    @own_points
    def frequencies(self, k=1, rotary=None):
        """Frequencies about all stable states of the path, from the unloaded shell on.

        Parameters
        ----------
        k : int, optional
            Number of frequencies, 1 by default.
        rotary : bool, optional
            As in ``Shell.frequencies``.

        Returns
        -------
        tuple
            Load factors, shape (m,), with 0 first if no displacements are prescribed; and a list of m :class:`Frequencies`, each with values, modes and gradients. The list ends before the first state that is not stable.
        """
        self._fixed("frequencies")
        start = self._from_zero and not np.any(self.shell.reduction[1])          # prescribed displacements have no unloaded state here
        lam, r = ([0.0], [Frequencies(self.shell, k, rotary)]) if start else ([], [])
        for i in range(len(self.d)):
            try:
                r.append(Frequencies(self.shell, k, rotary, (self, i)))
            except ValueError as e:
                if "not stable" not in str(e):
                    raise
                break
            lam.append(float(self.load_factors[i]))
        return np.array(lam), r

    @own_points
    def limit_point(self, number=0):
        """Limit point near which the path turns, found exactly.

        Parameters
        ----------
        number : int, optional
            0 for the first change between growing and falling load factors, 1 for the second, and so on.

        Returns
        -------
        structiga.analyses.LimitPoint
            Limit load, state, modes and gradient.

        Raises
        ------
        ValueError
            If the path does not turn that often.
        """
        self._fixed("limit points")
        lam = self.load_factors if self._held else np.r_[0.0 if self._start is None else self._start[1] - self._start[3], self.load_factors]
        turn = np.flatnonzero(np.diff(lam[1:]) * np.diff(lam[:-1]) < 0) + self._held
        if not 0 <= number < len(turn):
            raise ValueError(f"limit point {number}: the load factors of the path turn {len(turn)} times")
        return LimitPoint(self.shell, self.d[turn[number]], self.load_factors[turn[number]])


def _settled(changes, size):
    """Whether an iteration of Newton's type is at its end: the last change is below 1e-10 of `size`, or only rounding is left, which is so if the changes are below 1e-8 and no longer fall as they would without it.
    A thin shell has the load factor of a branch point to about 1e-9 only: with 1e-10 alone the iteration ends by chance."""
    c = np.abs(changes[-2:])
    return c[-1] <= 1e-10 * abs(size) or (len(changes) > 2 and c.max() <= 1e-8 * abs(size) and c[1] > 0.1 * c[0])


class LimitPoint:
    r"""Limit point of a nonlinear path: the largest or smallest load factor.

    Parameters
    ----------
    shell : Shell or Structure
        Model with its loads.
    d : array_like
        Displacements close to the limit point, shape (n,).
    load_factor : float
        Load factor of this state.
    reach : float, optional
        Largest distance from the start, as the norm of the free displacements, after which the search is given up. No limit by default.

    Attributes
    ----------
    load_factor : float
        Load factor of the limit point.
    d : numpy.ndarray
        Displacements, shape (n,).
    mode, left : numpy.ndarray
        Right and left null vector of the tangent stiffness, shape (n,).
    iterations : int
        Number of Newton iterations.

    Raises
    ------
    RuntimeError
        If the iteration does not converge.
    ValueError
        If the point is a bifurcation, where the load factor has no gradient of this kind.

    See Also
    --------
    Nonlinear.limit_point : Starts from a computed path.

    Notes
    -----
    The equations :math:`R(q, \lambda) = 0` and :math:`g(q, \lambda) = 0` are solved together by Newton's method. The number :math:`g` comes from the tangent :math:`J`, bordered by
    fixed vectors, and vanishes where :math:`J` is singular [1]_,

    .. math::

        \begin{bmatrix} J & b \\ b^T & 0 \end{bmatrix} \begin{Bmatrix} v \\ g \end{Bmatrix} = \begin{Bmatrix} 0 \\ 1 \end{Bmatrix}, \qquad g' = -w^T J' v,

    with the solution :math:`w` of the transposed equations. The derivatives :math:`J'` are exact. At the limit point :math:`w` is the left null vector. Multiplied by it, the derivative of
    :math:`f_{int}(d) = \lambda f_{ext}(d)` contains no change of the displacements, so with :math:`y = Z w`

    .. math::

        \frac{\partial \lambda}{\partial P} = \frac{y^T (\partial f_{int} / \partial P - \lambda\, \partial f_{ext} / \partial P)}{y^T (f_{ext} - J d_0)} ,

    where :math:`d_0` are the prescribed displacements. No adjoint equation has to be solved.

    References
    ----------
    .. [1] A. Griewank and G. W. Reddien, "Characterization and computation of generalized turning points", *SIAM Journal on Numerical Analysis* 21 (1984) 176-185.
       doi:10.1137/0721012
    """

    kind = "limit"

    def __repr__(self):
        return f"LimitPoint(load factor {self.load_factor:.6g})"

    def __init__(self, shell, d, load_factor, reach=np.inf):
        self.shell = s = shell
        Z, d0 = s.reduction
        lam, d = float(load_factor), np.array(d, float).ravel()
        q = _lu(Z.T @ Z).solve(Z.T @ (d - lam * d0))
        n, b, first, steps, loads = len(q), None, q, [], []
        for self.iterations in range(1, 31):
            d = Z @ q + lam * d0
            full, f = s._inner_tangent(d), s.calc_fext(d)
            KL = s.calc_KL(d) if s.follower else None
            full = full if KL is None else full - lam * KL
            J = sp.csc_matrix(Z.T @ full @ Z)
            if b is None:                                       # the border: the mode of the smallest eigenvalue in the size of the matrix
                lu, x = _lu(J), np.random.default_rng(0).standard_normal(n)
                for _ in range(6):
                    x = lu.solve(x)
                    x /= np.linalg.norm(x)
                b = sp.csc_matrix((x * np.abs(J.diagonal()).mean())[:, None])
            lu, one = _lu(sp.bmat([[J, b], [b.T, None]]), True), np.r_[np.zeros(n), 1.0]
            v, w = lu.solve(one), lu.solve(one, "T")
            g, v, w = v[-1], Z @ v[:-1], Z @ w[:-1]
            R, Rl = Z.T @ (s._inner_force(d) - lam * f), Z.T @ (full @ d0 - f)
            h = gr.d_inner_tangent(s, d, w, v).d
            gl = 0.0
            if KL is not None:
                h = h - lam * gr.d_KL(s, d, w, v).d
                gl = w @ (KL @ v)
            # Newton step by the bordered matrix, which stays regular where J is not: dq = p + a z
            c = -np.r_[Z.T @ h, gl - h @ d0]                    # derivative of g with respect to q and lam
            A = sp.csc_matrix(sp.bmat([[J, sp.csc_matrix(Rl[:, None])], [sp.csc_matrix(c[None, :-1]), np.array([[c[-1]]])]]))
            scale = np.linalg.norm(c) / np.abs(J.diagonal()).mean()
            A = sp.csc_matrix(sp.diags(np.r_[np.ones(n), 1 / scale]) @ A)
            step = _lu(A, True).solve(-np.r_[R, g / scale])
            q, lam = q + step[:-1], lam + step[-1]
            steps.append(np.linalg.norm(step[:-1]))
            loads.append(step[-1])
            if np.isfinite(lam) and _settled(loads, lam) and steps[-1] <= 1e-7 * np.linalg.norm(q):
                break
            stalled = len(steps) > 9 and min(steps[-4:]) > 0.1 * min(steps[:-4])        # next to a second singular point the steps no longer fall
            if not np.isfinite(lam) or abs(lam) > 1e3 * max(abs(load_factor), 1e-300) or np.linalg.norm(q - first) > reach or stalled:
                lam = np.nan
                break
        else:
            lam = np.nan
        if not np.isfinite(lam) or abs(lam) > 1e3 * max(abs(load_factor), 1e-300):
            raise RuntimeError(f"no limit point was found from the load factor {load_factor:.6g}: start closer to it")
        self.d, self.load_factor = Z @ q + lam * d0, lam
        self.mode, self.left = (x.view(SmallState) for x in (v / np.linalg.norm(v), w / np.linalg.norm(w)))
        self._full = full
        self._work = float(self.left @ (f - full @ d0))
        if not abs(self._work) > 1e-7 * np.linalg.norm(f - full @ d0):
            raise ValueError(f"the singular point at the load factor {lam:.6g} is a bifurcation, not a limit point: the loads do no work on its mode")

    def gradient(self):
        """Derivative of the limit load factor.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative with respect to the geometry and the sections.
        """
        s, y, d, lam = self.shell, self.left, self.d, self.load_factor
        g = gr.d_inner(s, d, y) - lam * gr.d_fext(s, y, d)
        t = _tilts(s, [(lam * s.calc_fext(d) - s._inner_force(d), y), (-(self._full.T @ y), d)])
        g = (g if t is None else g + t) * (1 / self._work)
        g.value, g.d = lam, None
        return g


class _Step:
    def __init__(self, path, i):
        self.shell, self.gradient = path.shell, lambda l: path.gradient(l, i)
