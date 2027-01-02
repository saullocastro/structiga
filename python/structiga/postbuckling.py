r"""Post-buckling: critical points on nonlinear paths, branches, Koiter's initial post-buckling analysis, and load-carrying capacity with imperfections.

All functions use the derivatives of the discrete equations :math:`R(d, \lambda) = f_{int}(d) - \lambda f_{ext}(d)`, exact up to the fourth derivative of the energy; no difference quotients and no simplified strains.
"""
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .section import _few
from . import gradients as gr
from .analyses import Buckling, Eigenvalues, LimitPoint, Nonlinear, _lu, _modes, _settled, _tilts
from .eigen import buckling
from .imperfect import largest
from .model import TURNING, LinearState, SmallState
from .sparse import Factor

__all__ = ["BranchPoint", "Branch", "Knockdown", "Koiter", "MultiplePoint", "StateBuckling", "critical_points", "knockdown"]


# ---- derivatives of the residual ----
def _load_lists(model):
    """The growing and the constant loads for the kernel."""
    if not model._holds:
        return model._load_list()
    with model._constant():
        held = model._load_list()
    return model._load_list() + held


def _expandable(model, what):
    gr._no_contact(model, what)
    if any(l[1] in TURNING for l in _load_lists(model)):
        raise ValueError(f"{what}: the higher derivatives of edge moments and forces that turn with the shell are not available; use forces of constant direction, or flutter() for the stability under loads without a potential")


def _third(model, d, lam, a, b):
    """Vector R''[a, b] at the state (d, lam) for a constant load factor: the third derivative of the energy less that of the load potential."""
    r = np.asarray(model._k.adjoint(1, d, a, b)[3])            # elastic foundations are linear and have no part in it
    if model.follower:
        r = r - lam * _load_curvature(model, d, a, b)
    if model._holds:
        with model._constant():
            r = r - _load_curvature(model, d, a, b)
    return r


def _load_curvature(model, d, a, b):
    """Vector d(KL a) / d d . b. The force of a pressure is quadratic in the displacements, so the difference is exact."""
    r = 0.0
    if any(l[1] == "follower" for l in model._load_list()):
        f = [l for l in model._load_list() if l[1] == "follower"]
        r = (model._csr(model._k.load_tangent(f, d + b)) @ a - model._csr(model._k.load_tangent(f, d - b)) @ a) / 2
    return r + np.asarray(model._k.adjoint(1, d, a, b, heat=True)[3]) if model._heated() else r


def _fourth(model, d, lam, a, b, c):
    """Vector R'''[a, b, c]."""
    r = np.asarray(model._k.adjoint(4, d, a, b, c)[3])
    heat = lambda: np.asarray(model._k.adjoint(4, d, a, b, c, heat=True)[3]) if model._heated() else 0.0
    if model._holds:
        with model._constant():
            r = r - heat()
    return r - lam * heat()


def _asymmetry(model, d):
    """Largest difference between the load stiffness and its transpose, relative to its largest entry; 0 below 1e-4, which the quadrature of a rational surface leaves.
    The load stiffness is judged alone, as it can be 1e-8 of the elastic one."""
    Z, r = model.reduction[0], 0.0
    for K in (model.calc_KL(d) if model.follower else None, model._held_tangent(d)):
        if K is not None:
            A = sp.csr_matrix(Z.T @ K @ Z)
            big, e = abs(A).max(), abs(A - A.T).max()
            r = max(r, e / big if e > 1e-4 * big else 0.0)
    return r


def _conservative(model, d, what):
    """Refuse loads whose stiffness is not symmetric."""
    e = _asymmetry(model, d)
    if e:
        raise ValueError(f"{what}: the loads that follow the shell are not conservative, their stiffness differs by {e:.2g} from its transpose")


def _negative(J):
    """Number of negative eigenvalues of a symmetric matrix, from the signs of the pivots (Sylvester's law of inertia)."""
    if not np.all(np.isfinite(J.data)):
        raise RuntimeError("the tangent stiffness has entries that are not finite: the iteration diverged")
    s = 1 / np.sqrt(np.maximum(np.abs(J.diagonal()), 1e-300))
    A = sp.csc_matrix(sp.diags(s) @ J @ sp.diags(s))
    try:
        f = Factor(A, pivoting=False)
        if f.negative is not None:
            b = np.random.default_rng(0).standard_normal(A.shape[0])
            x = f.once(b)
            if np.abs(A @ x - b).max() <= 1e-6 * (abs(A) @ np.abs(x) + np.abs(b)).max():      # no pivot was so small that the signs of the others are lost
                return f.negative
    except RuntimeError:
        pass
    if A.shape[0] > 3000:
        raise ValueError("the signs of the eigenvalues of the tangent stiffness are not known: it is singular or nearly so at this state; change the size of the steps a little")
    return int(np.sum(np.linalg.eigvalsh(A.toarray()) < 0))


def _length(model):
    """Size of the control nets in the norm of the vectors, for displacements that may be zero."""
    return max(float(np.linalg.norm(s.patch.P - s.patch.P.reshape(-1, 3).mean(0))) for s in model.shells)


def _tangent(model, d, lam):
    J = model._inner_tangent(d)
    return J - lam * model.calc_KL(d) if model.follower else J


def _near_null(J, K, m, seed=0, tol=1e-8):
    """The m modes of the eigenvalues nearest to zero of J x = e K x, in order of their size, scaled to x' K x = 1."""
    lu, X = _lu(J), np.random.default_rng(seed).standard_normal((J.shape[0], m + 4))
    last = None
    for _ in range(60):
        X = np.linalg.qr(lu.once(K @ X))[0]                    # first apart from each other: close to the singular point they are nearly parallel
        X = X @ np.linalg.inv(np.linalg.cholesky(X.T @ (K @ X))).T
        e, V = np.linalg.eigh(X.T @ (J @ X))
        o = np.argsort(np.abs(e))
        X, e = X @ V[:, o], e[o]
        if last is not None and np.all(np.abs(e[:m] - last) <= tol * np.abs(e[m - 1]) + 1e-15):
            break
        last = e[:m]
    return e[:m], X[:, :m]


def _near_null_general(J, K, m, lu=None, transposed=False):
    """As `_near_null` for a matrix that is not symmetric: the m eigenvalues of J x = e K x nearest to zero, complex ones as well, and their modes."""
    n, lu = J.shape[0], lu or _lu(J)
    if m >= n - 1:
        e, V = la.eig((J.T if transposed else J).toarray(), K.toarray())
    else:
        op = spla.LinearOperator((n, n), lambda x: lu.solve(np.ravel(K @ x), "T" if transposed else "N"))
        e, V = spla.eigs(op, m, v0=np.random.default_rng(0).standard_normal(n), tol=1e-10)
        e = 1 / e
    o = np.argsort(np.abs(e))[:m]
    V = V[:, o]
    V = V / V[np.argmax(np.abs(V), 0), np.arange(len(o))]       # a real mode comes with any phase
    return e[o], V / np.sqrt(np.abs(np.einsum("ij,ij->j", V.conj(), K @ V)))


def _real(e):
    """Which of the eigenvalues are real, up to rounding."""
    return np.abs(np.imag(e)) <= 1e-9 * np.abs(e)


def _negative_general(J, K):
    """Number of negative real eigenvalues of J x = e K x for a matrix J that is not symmetric.

    Its real eigenvalues are not below the smallest one of its symmetric part S. If S + r K is positive definite, all negative ones are therefore among those of the size r."""
    S = sp.csc_matrix(J + J.T) / 2
    if not _negative(S):
        return 0
    m = 8
    while True:
        e = _near_null_general(J, K, m)[0]
        if m >= len(e) + 1 or m >= J.shape[0] - 1 or not _negative(sp.csc_matrix(S + 0.999 * np.abs(e[-1]) * K)):
            return int(np.sum(_real(e) & (e.real < 0)))
        m *= 2


# ---- critical points ----
class BranchPoint:
    r"""Bifurcation point: a second path of equilibrium states leaves the path here.

    Parameters
    ----------
    shell : Shell or Structure
        Model with its loads.
    d : array_like
        Displacements close to the point, shape (n,).
    load_factor : float
        Load factor of this state.
    mode : array_like, optional
        Estimate of the mode, shape (n,). By default that of the smallest eigenvalue of the tangent stiffness.

    Attributes
    ----------
    load_factor : float
        Critical load factor.
    d : numpy.ndarray
        Displacements at the point, shape (n,).
    mode : numpy.ndarray
        Buckling mode, scaled to the largest displacement 1, shape (n,).
    tangent : numpy.ndarray
        Derivative of the displacements with respect to the load factor on the path that was followed, without its share of the mode, shape (n,).
    iterations : int
        Number of Newton iterations.
    defect : float
        Force that would have to be added along the mode to make the path branch, relative to the load. Zero up to rounding, else the point is refused.

    Raises
    ------
    RuntimeError
        If the iteration does not converge.
    ValueError
        If the point is no branch point: a limit point, or a path that turns off smoothly because of an imperfection; or a multiple one.

    See Also
    --------
    structiga.analyses.LimitPoint : The other kind of critical point, where the load does work on the mode.
    critical_points : Finds both on a path.

    Notes
    -----
    A point :math:`(q, \lambda)` where the tangent stiffness :math:`J` is singular, :math:`J \phi = 0`, :math:`J^T w = 0`, is a limit point if :math:`w \cdot R_{,\lambda} \ne 0`. If the product vanishes,
    two paths cross. Newton's method for :math:`R = 0` and the singularity of :math:`J` alone is singular at a branch point. With one number :math:`\beta` that unfolds it,

    .. math::

        R(q, \lambda) + \beta\, b = 0, \qquad g(q, \lambda) = 0, \qquad w \cdot R_{,\lambda} = 0,

    the equations are regular at a simple branch point; such extended systems go back to [1]_. The vectors :math:`\phi, w` and the number g follow from the bordered matrix as in :class:`LimitPoint`, whose border b is the
    first estimate of the mode. All derivatives are exact, so the convergence is quadratic. At the solution :math:`\beta` must vanish. It does so if the parameters of the structure
    keep the branch point, as a symmetry does; an imperfection makes :math:`\beta \ne 0`.

    References
    ----------
    .. [1] G. Moore, "The numerical treatment of non-trivial bifurcation points", *Numerical Functional Analysis and Optimization* 2 (1980) 441-472. doi:10.1080/01630568008816070
    """

    kind = "branch"

    def __repr__(self):
        return f"BranchPoint(load factor {self.load_factor:.6g})"

    def __init__(self, shell, d, load_factor, mode=None):
        _expandable(shell, "branch points")
        self.shell = s = shell
        Z, d0 = s.reduction
        lam, d = float(load_factor), np.array(d, float).ravel()
        back = _lu(Z.T @ Z)
        q = back.solve(Z.T @ (d - lam * d0))
        n, follow = len(q), s.follower
        self._K = sp.csr_matrix(Z.T @ s.calc_K0() @ Z)
        J = sp.csc_matrix(Z.T @ _tangent(s, d, lam) @ Z)
        near = _near_null_general if _asymmetry(s, d) else _near_null
        b = back.solve(Z.T @ np.asarray(mode, float)) if mode is not None else near(J, self._K, 1)[1][:, 0].real
        b = b / np.linalg.norm(b) * np.abs(J.diagonal()).mean()
        border = sp.csc_matrix(b[:, None])
        beta, start, steps, loads = 0.0, lam, [], []
        for self.iterations in range(1, 26):
            d = Z @ q + lam * d0
            f, KL = s.calc_fext(d), s.calc_KL(d) if follow else None
            full = s._inner_tangent(d) - (lam * KL if follow else 0 * s.calc_K0())
            J = sp.csc_matrix(Z.T @ full @ Z)
            lu, one = _lu(sp.bmat([[J, border], [border.T, None]]), True), np.r_[np.zeros(n), 1.0]
            v, w = lu.solve(one), lu.solve(one, "T")
            g, v, w = v[-1], v[:-1], w[:-1]
            Rl = Z.T @ (full @ d0 - f)
            z = lu.solve(np.r_[Rl, 0.0])[:-1]
            R, V, W, tau = Z.T @ (s._inner_force(d) - lam * f) + beta * b, Z @ v, Z @ w, d0 - Z @ z
            h = -self._left_third(d, lam, W, V)                 # derivatives of g and of w . R_,lambda with respect to the full displacements
            k = self._left_third(d, lam, W, tau)
            gl, kl = h @ d0, k @ d0
            if follow:
                gl += W @ (KL @ V)
                k = k - KL.T @ W
                kl -= W @ (KL @ tau) + W @ (KL @ d0)
            # dq = y0 + dl y1 + t v, where t is the part along the border
            y0, y1 = lu.solve(np.r_[-R, 0.0]), lu.solve(np.r_[-Rl, 0.0])
            zh, zk = Z.T @ h, Z.T @ k
            A = np.array([[zh @ y1[:-1] + gl, zh @ v], [zk @ y1[:-1] + kl, zk @ v]])
            r = -np.array([g + zh @ y0[:-1], w @ Rl + zk @ y0[:-1]])
            dl, t = la.solve(A / np.abs(A).max(0), r) / np.abs(A).max(0)
            step = y0[:-1] + dl * y1[:-1] + t * v
            q, lam, beta = q + step, lam + dl, beta + y0[-1] + dl * y1[-1] + t * g
            steps.append(np.linalg.norm(step)), loads.append(dl)
            if np.isfinite(lam) and _settled(loads, lam) and steps[-1] <= max(1e-7 * np.linalg.norm(q), 1e-12 * _length(s)) and abs(lam - start) <= 10 * abs(start):
                break
            stalled = len(steps) > 9 and min(steps[-4:]) > max(0.1 * min(steps[:-4]), 1e-3 * max(steps))        # no progress; near the end rounding may keep the steps up
            if not np.isfinite(lam) or abs(lam - start) > 10 * max(abs(start), 1e-300) or stalled:
                raise RuntimeError(f"no branch point was found from the load factor {start:.6g}: start closer to it")
        else:
            raise RuntimeError(f"no branch point was found from the load factor {start:.6g}: the iteration does not converge")
        self.d, self.load_factor = Z @ q + lam * d0, lam
        self.defect = float(abs(beta) * np.linalg.norm(b) / max(np.linalg.norm(lam * (Z.T @ (f - full @ d0))), 1e-300))
        if self.defect > 1e-6:
            raise ValueError(f"the path does not branch at the load factor {lam:.6g}: a force of {self.defect:.2g} of the load is missing along the mode. It is a limit point, or an imperfection turns the path aside")
        J = sp.csc_matrix(J + 1e-9 * abs(J).max() * sp.identity(n))
        e = _near_null(J, self._K, 2, tol=1e-3)[0] if near is _near_null else near(J, self._K, 2)[0]
        if abs(e[1]) < 1e-6:
            raise ValueError(f"several modes buckle together at the load factor {lam:.6g}: their branches cannot be told by one mode. Use a model of one symmetric part, an imperfection, or Koiter")
        size = largest(s, V)
        self.mode, self.left = (V / size).view(SmallState), W / np.linalg.norm(W)
        self._full, self._lu, self._b, self._n = full, lu, b, n
        c = self.mode @ (s.calc_K0() @ tau) / (self.mode @ (s.calc_K0() @ self.mode))
        self._tau, self.tangent = tau, tau - c * self.mode
        self._adjoint = zh, zk, gl, kl, Rl, v, w, z
        self.f = f

    def _left_third(self, d, lam, w, a):
        """Derivative of w' J(d) a with respect to d."""
        s = self.shell
        r = np.asarray(s._k.adjoint(1, d, w, a)[3]) if not s._holds else gr.d_inner_tangent(s, d, w, a).d
        return r - lam * gr.d_KL(s, d, w, a).d if s.follower else r

    def _second(self, x, y):
        """Vector R''[x, y] for directions x = (displacements, load factor)."""
        s = self.shell
        r = _third(s, self.d, self.load_factor, x[0], y[0])
        if s.follower:
            KL = s.calc_KL(self.d)
            r = r - y[1] * (KL @ x[0]) - x[1] * (KL @ y[0])
        return r

    def expansion(self, unit=1.0):
        r"""Koiter's coefficients of the branch.

        Parameters
        ----------
        unit : float, optional
            Largest displacement of the mode at :math:`\xi = 1`, for example the thickness. 1 by default.

        Returns
        -------
        dict
            ``a``, ``b``: the branch is :math:`\lambda / \lambda_c = 1 + a \xi + b \xi^2 + \dots`; ``mode``: :math:`d_1` with the largest displacement `unit`, shape (n,); ``first``, ``second``: the terms of
            :math:`d = d_c + \xi\, d_{(1)} + \xi^2 d_{(2)}`, with the change of the load.

        Raises
        ------
        ValueError
            If no second path leaves the point.

        Notes
        -----
        The branch is expanded in the discrete equations themselves, with displacements and load factor in :math:`x(\xi) = x_c + \xi x_1 + \xi^2 x_2 + \dots`:

        .. math::

            w \cdot R''[x_1, x_1] = 0, \qquad R' x_2 = -\tfrac12 R''[x_1, x_1], \qquad w \cdot \left( R''[x_1, x_2] + \tfrac16 R'''[x_1, x_1, x_1] \right) = 0 .

        The first equation gives a, the last b. This is the expansion of Koiter [1]_ [2]_ at a point of the nonlinear path before buckling, so rotations before buckling are contained. For an asymmetric branch, a not zero, the value of
        b depends on the definition of :math:`\xi`: here :math:`\xi` is the part of :math:`d - d_c` along the mode in the inner product of the linear stiffness. For a symmetric branch it does not.

        References
        ----------
        .. [1] W. T. Koiter, *Over de stabiliteit van het elastisch evenwicht*, thesis, Delft, 1945; English translation NASA TT F-10833, 1967.
        .. [2] B. Budiansky, "Theory of buckling and post-buckling behavior of elastic structures", *Advances in Applied Mechanics* 14 (1974) 1-65. doi:10.1016/S0065-2156(08)70030-9
        """
        s, (Z, _), lam = self.shell, self.shell.reduction, self.load_factor
        w, phi, K = self.left, float(unit) * self.mode, s.calc_K0()
        t, m = (self.tangent, 1.0), (phi, 0.0)
        A, B, C = w @ self._second(m, m), w @ self._second(m, t), w @ self._second(t, t)
        r = B * B - A * C
        if not r > 0:
            raise ValueError(f"no second path leaves the point at the load factor {lam:.6g}")
        l1 = -A / (B + np.copysign(np.sqrt(r), B))
        # rounding of A: the parts of the sum are the forces of the single elements
        if abs(l1) < 1e-7 * abs(lam):
            l1 = 0.0
        x1 = phi + l1 * self.tangent, l1
        S = self._second(x1, x1)
        y = Z @ self._lu.solve(np.r_[-0.5 * (Z.T @ S), 0.0])[:-1]
        y = y - (phi @ (K @ y)) / (phi @ (K @ phi)) * phi
        cubic = _fourth(s, self.d, lam, x1[0], x1[0], x1[0]) / 6
        if s.follower:
            cubic = cubic - 0.5 * l1 * _load_curvature(s, self.d, x1[0], x1[0])
        l2 = -(w @ self._second(x1, (y, 0.0)) + w @ cubic) / (w @ self._second(x1, t))
        return dict(a=l1 / lam, b=l2 / lam, mode=phi, first=x1[0], second=y + l2 * self.tangent, _slope=B)

    def sensitivity(self, shape, unit=1.0):
        r"""Effect of a small imperfection of any shape, by Koiter's law.

        Parameters
        ----------
        shape : array_like
            Displacements of the control points that change the reference surface, for the amplitude 1, shape (n,).
        unit : float, optional
            As in :meth:`expansion`.

        Returns
        -------
        float
            Amplitude :math:`\bar\xi` of an imperfection in the shape of the mode with the same effect.

        Notes
        -----
        The change of the reference by :math:`\hat P` adds :math:`\rho = w \cdot R_{,P} \hat P` to the equation of the branch, which becomes, with the effect of the imperfection in proportion to the load,

        .. math::

            (1 - \Lambda)\, \xi + a \xi^2 + b \xi^3 = \Lambda \bar\xi, \qquad \Lambda = \lambda / \lambda_c .
        """
        P = np.asarray(shape, float).ravel()[:3 * self.shell._first[-1]].reshape(-1, 3)
        g = gr.d_inner(self.shell, self.d, self.left) - self.load_factor * gr.d_fext(self.shell, self.left, self.d)
        r = float(np.sum(np.asarray(g.P).reshape(-1, 3) * P))
        return r / (self.load_factor * float(self.left @ self._second((float(unit) * self.mode, 0.0), (self.tangent, 1.0))))

    def knockdown(self, amplitude, unit=1.0):
        r"""Ratio of the load-carrying capacity to the critical load for small imperfections, by Koiter's asymptotic law.

        Parameters
        ----------
        amplitude : float or array_like
            Amplitude :math:`\bar\xi` of the imperfection in the shape of the mode, in multiples of `unit`, or the result of :meth:`sensitivity` for another shape.
        unit : float, optional
            As in :meth:`expansion`.

        Returns
        -------
        numpy.ndarray
            :math:`\Lambda = \lambda_s / \lambda_c`; 1 where the branch rises, so that there is no limit load.

        Notes
        -----
        With both coefficients, the largest :math:`\Lambda` of the equation in :meth:`sensitivity`. For :math:`a = 0`, :math:`b < 0` this is

        .. math::

            (1 - \Lambda)^{3/2} = \tfrac{3 \sqrt 3}{2} \sqrt{-b}\, |\bar\xi|\, \Lambda ,

        and for :math:`a \ne 0`, with the sign of the imperfection that lowers the load, close to :math:`(1 - \Lambda)^2 = 4 |a \bar\xi| \Lambda`. The law holds for :math:`\bar\xi \to 0`.
        """
        e = self.expansion(unit)
        return _law(e["a"], e["b"], amplitude)

    def branch(self, sign=1, size=None, method="arc_length_crisfield", mixed=True, steps=20, **options):
        """Follow the path that leaves here.

        Parameters
        ----------
        sign : int, optional
            1 or -1: the direction along the mode.
        size : float, optional
            Largest displacement along the mode of the first state. By default a fifth of the thickness, measured by the stiffness as :math:`\\sqrt{12 D_{11} / A_{11}}`.
        method, mixed : optional
            As in ``Shell.nonlinear``; an arc length method.
        steps : int, optional
            Number of states, 20 by default.
        **options
            As in ``Shell.nonlinear``. By default there is no final load factor, and the arc length grows up to ten times the first one.

        Returns
        -------
        Branch
            The path, with all results of :class:`structiga.analyses.Nonlinear`.
        """
        return Branch(self, sign, size, method, mixed, steps, options)

    def gradient(self):
        r"""Derivative of the critical load factor.

        Returns
        -------
        structiga.gradients.ShapeGradient
            Derivative with respect to the geometry and the sections.

        Raises
        ------
        ValueError
            If a design parameter destroys the branch point, as the amplitude of an imperfection in the shape of the mode does. The critical load then falls with a power of the parameter below 1 and has no derivative.

        Notes
        -----
        With the solution of the transposed extended system the derivative of :math:`(q, \lambda, \beta)` needs no derivative of the state. With :math:`\tau` the derivative of the state with respect to the load factor it is that
        of the function

        .. math::

            L = y \cdot R(d) - y_g\, w^T J v + y_3\, w \cdot (J \tau - f)

        for fixed vectors, which is stationary with respect to all of them. The derivatives with respect to the single control points hold for changes of the geometry that keep the branch point, for
        example its symmetry; only for named parameters this is checked.
        """
        g = self._total(0)
        b = self._total(1)
        size = np.linalg.norm(self._b) / max(np.linalg.norm(self.shell.reduction[0].T @ (self.f - self._full @ self.shell.reduction[1])), 1e-300)
        r = g.parameters
        bad = [n for n, v in b.parameters.items() if abs(v) * size > 1e-5 * max(abs(r[n]), 1e-6 * max(map(abs, r.values())))]
        if bad:
            raise ValueError(f"the branch point does not survive a change of {bad}: the parameter acts as an imperfection, and the critical load has no derivative with respect to it. See Koiter's law, knockdown")
        g.value, g.d = self.load_factor, None
        return g

    def _total(self, which):
        """Gradient of the load factor (0) or of the number beta (1) by the transposed extended system."""
        s, (Z, d0), lam, d = self.shell, self.shell.reduction, self.load_factor, self.d
        zh, zk, gl, kl, Rl, v, w, z = self._adjoint
        # unknowns (dq, dl, dbeta), rows (R, g, w . R_l): M = [[J, Rl, b], [zh, gl, 0], [zk, kl, 0]]; M' y = unit vector
        # J' yR + zh yg + zk y3 = 0,  Rl . yR + gl yg + kl y3 = e0,  b . yR = e1
        e = np.eye(2)[which]
        ah, ak = (self._lu.solve(np.r_[-x, 0.0], "T") for x in (zh, zk))
        # yR = yg ah + y3 ak + c w; the first rows also ask that the multipliers of the border vanish
        A = np.array([[Rl @ ah[:-1] + gl, Rl @ ak[:-1] + kl, Rl @ w], [self._b @ ah[:-1], self._b @ ak[:-1], self._b @ w], [ah[-1], ak[-1], 0.0]])
        c = 1 / np.maximum(np.abs(A).max(0), 1e-300)
        yg, y3, k = la.solve(A * c, np.r_[e, 0.0]) * c
        Y, V, W, tau = Z @ (yg * ah[:-1] + y3 * ak[:-1] + k * w), Z @ v, Z @ w, d0 - Z @ z
        g = gr.d_inner(s, d, Y) - lam * gr.d_fext(s, Y, d) - yg * gr.d_inner_tangent(s, d, W, V) + y3 * gr.d_inner_tangent(s, d, W, tau) - y3 * gr.d_fext(s, W, d)
        if s.follower:
            g = g + (yg * lam) * gr.d_KL(s, d, W, V) - (y3 * lam) * gr.d_KL(s, d, W, tau)
        F, f = self._full, self.f
        rd = F.T @ Y - yg * self._left_third(d, lam, W, V) + y3 * self._left_third(d, lam, W, tau)
        if s.follower:
            rd = rd - y3 * (s.calc_KL(d).T @ W)
        t = _tilts(s, [(rd, d), (s._inner_force(d) - lam * f, Y), (-yg * (F.T @ W), V), (-yg * (F @ V) + y3 * (F @ tau - f), W), (y3 * (F.T @ W), tau)])
        return -1.0 * (g if t is None else g - t)


class MultiplePoint:
    """Several critical points that a path passes within 1e-6 of the load factor, such as the pairs of modes of a cylinder.

    Parameters
    ----------
    shell : Shell or Structure
        Model with its loads.
    d : array_like
        Displacements close to the point, shape (n,).
    load_factor : float
        Load factor.
    count : int
        Number of eigenvalues of the tangent stiffness that change their sign.

    Attributes
    ----------
    load_factor, d, count
        As given.
    modes : numpy.ndarray
        Their modes in the columns, with the largest displacement 1, shape (n, count).
    """

    kind = "multiple"

    def __repr__(self):
        return f"MultiplePoint(load factor {self.load_factor:.6g}, {self.count} modes)"

    def __init__(self, shell, d, load_factor, count):
        self.shell, self.d, self.load_factor, self.count = shell, np.asarray(d, float), float(load_factor), int(count)
        Z = shell.reduction[0]
        near = _near_null_general if _asymmetry(shell, self.d) else _near_null
        X = Z @ near(sp.csc_matrix(Z.T @ _tangent(shell, self.d, self.load_factor) @ Z), sp.csr_matrix(Z.T @ shell.calc_K0() @ Z), self.count)[1].real
        self.modes = (X / [largest(shell, x) for x in X.T]).view(SmallState)

    def branch(self, *args, **options):
        """Refused: several branches leave the point.

        Parameters
        ----------
        *args, **options
            Not used.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError(f"{self.count} modes buckle together at the load factor {self.load_factor:.6g}: which branch? Use a model of one symmetric part, an imperfection, or Koiter with all modes")

    gradient = branch


def _between(model, a, b, t):
    """Equilibrium state on the path between two states (free displacements, load factor) at the part t of the chord."""
    Z, d0 = model.reduction
    c = np.r_[b[0] - a[0], 0.0]
    size, still = np.linalg.norm(c), np.linalg.norm(c) <= 1e-9 * _length(model)                  # still: nothing moves before the buckling, the load is the coordinate
    q, lam = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
    goal = c[:-1] @ q
    for _ in range(30):
        d = Z @ q + lam * d0
        J, f = _tangent(model, d, lam), model.calc_fext(d)
        lu = _lu(Z.T @ J @ Z)
        y0, y1 = lu.solve(-(Z.T @ (model._inner_force(d) - lam * f))), lu.solve(Z.T @ (f - J @ d0))
        dl = 0.0 if still else (goal - c[:-1] @ (q + y0)) / (c[:-1] @ y1)
        step = y0 + dl * y1
        q, lam = q + step, lam + dl
        if np.linalg.norm(step) <= max(1e-9 * np.linalg.norm(q), 1e-9 * size, 1e-13 * _length(model)):
            return q, lam
    raise RuntimeError(f"no state was found on the path between the load factors {a[1]:.6g} and {b[1]:.6g}: use smaller steps")


def critical_points(path, most=None, last=None, again=False):
    r"""Limit points and branch points on a nonlinear path, in their order.

    Parameters
    ----------
    path : Nonlinear
        A computed path.
    most : int, optional
        Stop after so many points. By default all.
    last : int, optional
        Number of the last step that is looked at, by default the last one of the path.
    again : bool, optional
        True where the function calls itself for a part of the path with shorter steps.

    Returns
    -------
    list
        :class:`structiga.analyses.LimitPoint`, :class:`BranchPoint` and, where several modes meet, :class:`MultiplePoint`; each has ``kind``, ``load_factor``, ``d``.

    Raises
    ------
    ValueError
        If the shell has contacts, or the mode of a point is not found.

    Warns
    -----
    RuntimeWarning
        If the solver has jumped from the path to another one beyond a limit point.

    Notes
    -----
    Between two states the number of negative eigenvalues of the tangent stiffness changes by the number of critical points that the path passes. It is the number of negative pivots of the factorised matrix. The
    load factor turns at a limit point and goes on at a branch point: the signs of its derivative along the path at both states tell which one it is. If more than one point lies between two states, the
    interval is halved. An imperfection opens a small gap between two paths next to a branch point, and an arc length step can jump over it: the load then rises beyond a limit point. The function warns, and ends with this
    limit point, as the later steps belong to another path.

    Two points of opposite effect in one step leave the number as it was. They are looked for with the modes of the three eigenvalues next to zero of :math:`J x = e K_0 x` at the second state: if :math:`x \cdot J x` goes
    towards zero at the first state and comes from there at the second, by its exact derivatives along the path, and the two tangents to its curve meet beyond zero, the step is halved.

    A pressure on a shell with a free edge has a load stiffness that is not symmetric. Then J has no Sylvester's law, and its real negative eigenvalues are counted themselves. A state where
    two eigenvalues become complex is no point of the path of equilibrium: such a structure loses its stability by growing oscillations (flutter), which this function does not look for.
    """
    model = path.shell
    gr._no_contact(model, "critical points")
    general = any(_asymmetry(model, path.d[i]) for i in {0, len(path.d) - 1})
    Z, d0 = model.reduction
    K, back = sp.csr_matrix(Z.T @ model.calc_K0() @ Z), _lu(Z.T @ Z).solve

    def state(q, lam):
        d = Z @ q + lam * d0
        J = _tangent(model, d, lam)
        A = sp.csc_matrix(Z.T @ J @ Z)
        return dict(q=q, lam=lam, d=d, J=A, n=_negative_general(A, K) if general else _negative(A), f=Z.T @ (model.calc_fext(d) - J @ d0), rate=None)

    def rate(s):
        if s["rate"] is None:
            s["rate"] = _lu(s["J"]).solve(s["f"])
        return s["rate"]

    def lowest(s):
        """Left and right modes of the eigenvalues next to zero."""
        m = min(3, len(s["q"]) - 5)
        if not general:
            V = _near_null(s["J"], K, m, tol=1e-4)[1]
            return V, V
        lu = _lu(s["J"])
        (e, V), (g, W) = (_near_null_general(s["J"], K, m, lu, t) for t in (False, True))
        V, W, e, g = V[:, _real(e)].real, W[:, _real(g)].real, e[_real(e)].real, g[_real(g)].real
        W = W[:, [np.argmin(np.abs(g - x)) for x in e]]
        return W / np.einsum("ij,ij->j", W, K @ V), V

    def slope(s, w, v):
        """Derivative of w . J v with respect to the load factor along the path."""
        w, v = Z @ w, Z @ v
        h, c = np.asarray(model._k.adjoint(1, s["d"], w, v)[3]) if not model._holds else gr.d_inner_tangent(model, s["d"], w, v).d, 0.0
        if model.follower:
            h, c = h - s["lam"] * gr.d_KL(model, s["d"], w, v).d, w @ (model.calc_KL(s["d"]) @ v)
        return h @ (Z @ rate(s) + d0) - c

    def touches(a, b):
        """Whether an eigenvalue may pass zero and come back between two states with as many negative ones.

        For the modes of the second state the quotient w . J v is followed; it is not below the eigenvalue. At the first state of a path the modes would not help, as all eigenvalues are 1 there."""
        dl = b["lam"] - a["lam"]
        for w, v in zip(*(x.T for x in lowest(b))):
            p, q = w @ (a["J"] @ v), w @ (b["J"] @ v)
            t = np.sign(q)
            k = t * dl * slope(b, w, v)
            if p * q > 0 and k > abs(q):                        # it comes from beyond zero, if its curve is followed back far enough
                g = t * dl * slope(a, w, v)
                x = (abs(p) - abs(q) + k) / (k - g)             # where the two tangents meet
                if g < 0 and 0 < x < 1 and abs(p) + g * x < 0:
                    return True
        return False

    def points(a, b, depth=0):
        """Critical points between two states."""
        change, c = b["n"] - a["n"], b["q"] - a["q"]
        turned = b.get("turned", None)
        if change == 0 and not turned and (depth > 8 or not touches(a, b)):
            return []
        s = [np.sign(rate(x) @ c) for x in (a, b)]
        if abs(change) == 1:
            e, V = crossing(max((a, b), key=lambda x: x["n"]))
            near = min((a, b), key=lambda x: abs(V @ (x["J"] @ V)))
            lo, hi = sorted((a["lam"], b["lam"]))
            close = lambda p: np.linalg.norm(back(Z.T @ (p.d - p.load_factor * d0)) - near["q"]) <= 1.5 * np.linalg.norm(c) + 1e-9 * _length(model)
            try:                                                # Newton's method may run to another point close by: then the interval is halved
                if s[0] != s[1]:
                    p = LimitPoint(model, near["d"], near["lam"], 20 * np.linalg.norm(c) + 1e-6 * _length(model))
                    top = p.load_factor >= hi if s[0] > 0 else p.load_factor <= lo          # a maximum between two states is not below them
                    if (top or abs(p.load_factor - near["lam"]) <= 1e-9 * abs(near["lam"])) and close(p):
                        return [p]
                else:
                    p = BranchPoint(model, near["d"], near["lam"], Z @ V)
                    if lo - 0.05 * (hi - lo) <= p.load_factor <= hi + 0.05 * (hi - lo) and close(p):
                        return [p]
            except (ValueError, RuntimeError):
                if depth > 12:
                    raise
        if abs(change) > 1 and np.linalg.norm(c) <= 1e-6 * np.linalg.norm(b["q"]) and abs(b["lam"] - a["lam"]) <= 1e-6 * abs(b["lam"]) or depth > 24:
            return [MultiplePoint(model, a["d"], a["lam"], abs(change))]
        m = state(*_between(model, (a["q"], a["lam"]), (b["q"], b["lam"]), 0.4837))      # not at a round part, where symmetric steps would meet the point itself
        if turned:
            m["turned"], b = (m["lam"] - a["lam"]) * (b["lam"] - m["lam"]) < 0, dict(b, turned=False)
        r = points(a, m, depth + 1)
        return r if most is not None and len(r) >= most else r + points(m, b, depth + 1)

    def crossing(s):
        """The negative eigenvalue next to zero, which is the one that has changed its sign, and its mode."""
        for m in (3, 8, 20):
            e, V = (_near_null_general if general else _near_null)(s["J"], K, min(m, len(s["q"]) - 5))
            if general:
                e, V = e[_real(e)].real, V[:, _real(e)].real
            if np.any(e < 0):
                k = np.flatnonzero(e < 0)[0]
                return e[k], V[:, k]
        raise ValueError(f"the mode of the critical point next to the load factor {s['lam']:.6g} was not found: use smaller steps")

    q, lam = list(path._free), list(path.load_factors)
    if path._from_zero:
        q, lam = [np.zeros(Z.shape[1])] + q, [0.0] + lam
    def jumped(a, b):
        """First critical point after the state a, found with short steps, if the solver went on from there to a state b of another path; else None."""
        dl = 0.1 * (b["lam"] - a["lam"])
        if again or not dl > 0:
            return None
        o = dict(final_load_factor=None, maxArcLength=1e30, stop_criterion=lambda an: len(an.cs) > 40 or an.increments[-1] > b["lam"] or an.increments[-1] < max([a["lam"]] + an.increments[:-1]))
        try:
            p = critical_points(Nonlinear(model, "arc_length_crisfield", o, start=(a["q"], a["lam"], dl * rate(a), dl)), 1, again=True)
        except (ValueError, RuntimeError):
            return None
        return p[0] if p and p[0].kind != "multiple" and a["lam"] < p[0].load_factor < b["lam"] else None

    last = len(q) if last is None else last + 1 + path._from_zero
    a, r = state(q[0], lam[0]), []
    for k in range(1, last):
        b = state(q[k], lam[k])
        gap = None
        try:
            new = points(a, b)
        except (ValueError, RuntimeError):
            gap = jumped(a, b)
            if gap is None:
                raise
        if gap is not None:                                     # the load rises beyond a limit point, or the solver lost the path: both states are not on one path
            warnings.warn(f"the path turns {'back' if gap.kind == 'limit' else 'aside'} at the load factor {gap.load_factor:.6g}, but the solver went on to another path, on which the load rises to {b['lam']:.6g}: the steps after it do not belong to this path. "
                          "Use smaller steps", RuntimeWarning, stacklevel=2)
            return r + [gap]
        r += new
        if most is not None and len(r) >= most:
            return r[:most]
        a = b
    return r


class Branch(Nonlinear):
    r"""Path that leaves a branch point.

    Parameters
    ----------
    point : BranchPoint
        Where it starts.
    sign, size, method, mixed, steps : optional
        As in :meth:`BranchPoint.branch`.
    options : dict, optional
        The other options there.

    Attributes
    ----------
    point : BranchPoint
        The start, which is not among the steps.
    load_factors, d
        As in :class:`structiga.analyses.Nonlinear`. The first state lies at the distance `size` along the mode.

    Raises
    ------
    RuntimeError
        If the first state is not found.
    ValueError
        If the sign, the method or the number of steps is not possible.

    Notes
    -----
    The first state is found by Newton's method from the expansion :math:`d_c + \xi d_{(1)} + \xi^2 d_{(2)}`, with the part along the mode held, so it cannot fall back on the other path. From there the
    arc length method of structsolve goes on.
    """

    def __init__(self, point, sign=1, size=None, method="arc_length_crisfield", mixed=True, steps=20, options=None):
        s, (Z, d0) = point.shell, point.shell.reduction
        if sign not in (1, -1):
            raise ValueError(f"sign {sign}: use 1 or -1")
        if method not in ("arc_length_crisfield", "arc_length_riks"):
            raise ValueError(f"method {method!r}: a branch needs 'arc_length_crisfield' or 'arc_length_riks'")
        if size is None:
            x = s.shells[0]
            C = x._laws[0].C.mean(0) if x._varies else x.section.C
            size = 0.2 * np.sqrt(12 * C[3, 3] / C[0, 0])
        e = point.expansion(size)
        back = _lu(Z.T @ Z).solve
        q0, lc = back(Z.T @ (point.d - point.load_factor * d0)), point.load_factor
        lam = lc * (1 + sign * e["a"] + e["b"])
        q = back(Z.T @ (point.d + sign * e["first"] + e["second"] - lam * d0))
        if not 0.5 < lam / lc < 2:                              # too far for the expansion: along the mode alone
            q, lam = q0 + sign * back(Z.T @ e["mode"]), lc
        c = Z.T @ (s.calc_K0() @ e["mode"])
        m = back(Z.T @ e["mode"])
        goal = c @ q0 + sign * (c @ m)
        changes = []
        for _ in range(40):
            d = Z @ q + lam * d0
            J, f = _tangent(s, d, lam), s.calc_fext(d)
            A = sp.csc_matrix(Z.T @ J @ Z)
            k = np.abs(A.diagonal()).mean() / np.linalg.norm(c)
            lu = _lu(sp.bmat([[A, sp.csc_matrix(k * c[:, None])], [sp.csc_matrix(k * c[None]), None]]), True)
            r, g = k * (goal - c @ q), Z.T @ (f - J @ d0)
            y0, y1 = lu.solve(np.r_[-(Z.T @ (s._inner_force(d) - lam * f)), r]), lu.solve(np.r_[g, 0.0])
            dl = -y0[-1] / y1[-1]                               # the force along the border must vanish
            step = (y0 + dl * y1)[:-1]
            q, lam = q + step, lam + dl
            if not np.all(np.isfinite(q)):
                break
            changes.append(np.linalg.norm(step))
            if _settled(changes, np.linalg.norm(q)):
                break
        else:
            lam = np.nan
        if not np.isfinite(lam):
            raise RuntimeError(f"the first state of the branch at the load factor {lc:.6g} was not found: use a smaller size than {size:.3g}")
        self.point = point
        options = dict(options or {})
        options.setdefault("final_load_factor", None)
        options.setdefault("maxArcLength", 1e30)
        stop, count = options.pop("stop_criterion", None), int(steps) - 1
        if count < 1:
            raise ValueError(f"{steps} steps: at least 2 are needed")
        options["stop_criterion"] = lambda an: len(an.cs) >= count or (stop is not None and bool(stop(an)))
        super().__init__(s, method, options, mixed, start=(q, lam, q - q0, lam - lc))


# ---- Koiter with several modes ----
def _law(a, b, amplitude):
    """Largest L of (1 - L) x + a x^2 + b x^3 = L e before the path turns, for every amplitude e."""
    out = []
    for e in np.atleast_1d(np.asarray(amplitude, float)):
        e = -abs(e) if a > 0 else abs(e)                        # the sign that lowers the load
        if e == 0 or (a == 0 and b >= 0):
            out.append(1.0)
            continue
        # L = (x + a x^2 + b x^3) / (x + e); dL = 0: (1 + 2 a x + 3 b x^2)(x + e) - (x + a x^2 + b x^3) = 0
        r = np.roots([2 * b, a + 3 * b * e, 2 * a * e, e]) if b else np.roots([a, 2 * a * e, e])
        x = np.real(r[np.abs(np.imag(r)) < 1e-9 * np.abs(r)])
        x = x[x * e > 0]
        L = (x + a * x**2 + b * x**3) / (x + e)
        L = L[(L > 0) & (L <= 1)]
        out.append(float(L[np.argmin(np.abs(x[:len(L)]))]) if len(L) else 1.0)
    return np.array(out).reshape(np.shape(amplitude))


class Koiter:
    r"""Initial post-buckling with one or several modes: the energy reduced to the amplitudes of the modes.

    Parameters
    ----------
    model : Shell or Structure
        Model with its loads. They must be conservative.
    modes : int, optional
        Number of modes, 1 by default. Take all whose load factors lie close together, and those of other load factors that they drive.
    unit : float, optional
        Largest displacement of every mode at the amplitude 1, for example the thickness. 1 by default.
    state : tuple, optional
        Point of a nonlinear path ``(d, load_factor)`` below but close to the critical load. By default the state before buckling is linear in the load, without the effect of its displacements, as in linear buckling.
    pick : list of int, optional
        Numbers of the modes to use, from 0. By default the first ones.

    Attributes
    ----------
    load_factors : numpy.ndarray
        Critical load factors :math:`\lambda_i` of the modes.
    modes : numpy.ndarray
        Modes in the columns, with the largest displacement `unit`, shape (n, m).
    second : numpy.ndarray
        Second order displacements :math:`d_{ij}`, shape (m, m, n).
    slope : numpy.ndarray
        :math:`p_i = -\phi_i^T J' \phi_i > 0` with the derivative :math:`J'` of the tangent stiffness with respect to the load factor.
    A, B : numpy.ndarray
        Coefficients of the reduced energy, shapes (m, m, m) and (m, m, m, m), symmetric.

    Raises
    ------
    ValueError
        If the loads are not conservative, or fewer modes exist.

    See Also
    --------
    BranchPoint.expansion : The exact coefficients at a point of the nonlinear path, for a single mode.

    Notes
    -----
    With :math:`d = d_0(\lambda) + \sum_i \xi_i \phi_i + \sum_{ij} \xi_i \xi_j d_{ij}` the energy above the state before buckling becomes [1]_ [2]_ [3]_

    .. math::

        \Pi = \frac12 \sum_i p_i (\lambda_i - \lambda)\, \xi_i^2 + \sum_{ijk} A_{ijk}\, \xi_i \xi_j \xi_k + \sum_{ijkl} B_{ijkl}\, \xi_i \xi_j \xi_k \xi_l, \qquad
        A_{ijk} = \tfrac16 \Pi'''[\phi_i, \phi_j, \phi_k], \quad B_{ijkl} = \tfrac1{24} \Pi''''[\phi_i, \phi_j, \phi_k, \phi_l] - \tfrac12\, d_{ij}^T J d_{kl},

    where the last term is taken symmetric. The second order fields follow from

    .. math::

        J d_{ij} + J' \Phi\, c = -\tfrac12 \Pi'''[\phi_i, \phi_j], \qquad \phi_k^T J' d_{ij} = 0 \;\text{for all } k .

    The derivatives of the energy are those of the discrete shell, taken at the undeformed shell or, with `state`, at the given point. For one mode :math:`\lambda / \lambda_1 = 1 + a \xi + b \xi^2` with
    :math:`a = 3 A_{111} / (p_1 \lambda_1)` and :math:`b = 4 B_{1111} / (p_1 \lambda_1)`. An imperfect reference adds :math:`\lambda \sum_i r_i \xi_i`.

    Modes that do not belong to the set but have load factors close to it make :math:`d_{ij}` large and the range of validity small: then they belong into the set. The second order fields resolve membrane stresses that
    oscillate twice as fast as the modes, so b needs a finer mesh than the critical load: check it by refinement.

    References
    ----------
    .. [1] W. T. Koiter, *Over de stabiliteit van het elastisch evenwicht*, thesis, Delft, 1945; English translation NASA TT F-10833, 1967.
    .. [2] B. Budiansky, "Theory of buckling and post-buckling behavior of elastic structures", *Advances in Applied Mechanics* 14 (1974) 1-65. doi:10.1016/S0065-2156(08)70030-9
    .. [3] E. Byskov and J. W. Hutchinson, "Mode interaction in axially stiffened cylindrical shells", *AIAA Journal* 15 (1977) 941-948. doi:10.2514/3.7388
    """

    def __init__(self, model, modes=1, unit=1.0, state=None, pick=None):
        _expandable(model, "Koiter's analysis")
        self.model, self.unit, self.state = model, float(unit), state
        Z, d0 = model.reduction
        _conservative(model, None if state is None else np.asarray(state[0], float), "Koiter's analysis")
        pick = list(range(modes)) if pick is None else [int(i) for i in pick]
        if not pick or min(pick) < 0:
            raise ValueError(f"modes {pick}: at least one is needed")
        m = len(pick)
        if state is None and model._holds:
            raise ValueError("Koiter's analysis with loads that stay constant needs a state: Koiter(model, state=(path.d[i], path.load_factors[i])) with a step of a nonlinear path a little below the critical load")
        if state is None:
            b = Buckling(model, max(pick) + 1)
            if len(b.values) <= max(pick) or not np.all(b.values[pick] > 0):
                raise ValueError(f"load factors {b.values}: the modes {pick} are not all there with positive load factors")
            self.linear, lam, X = b.prebuckling, b.values[pick], b.modes[:, pick]
            slope = model.calc_KG(self.linear.d, False) - model.calc_KL()
            base, at = float(lam.min()), np.zeros(model.n)
            J = self.linear.K + base * slope
            self._load = 0.0 if not model.follower else base
        else:
            at, base = np.asarray(state[0], float).ravel(), float(state[1])
            J = _tangent(model, at, base)
            A = sp.csc_matrix(Z.T @ J @ Z)
            rate = Z @ _lu(A).solve(Z.T @ (model.calc_fext(at) - J @ d0)) + d0
            slope = _slope(model, at, base, rate)
            mu, V = _pencil(A, sp.csr_matrix(Z.T @ slope @ Z), max(pick) + 1)
            lam, X = base + mu[pick], Z @ V[:, pick]
            self.linear, self._rate, self._load = None, rate, base
        X = X * [self.unit / largest(model, x) for x in X.T]
        p = -np.sum(X * (slope @ X), 0)
        if not np.all(p > 0):
            raise ValueError(f"the modes {pick} do not lose their stiffness with a growing load factor")
        self.load_factors, self.modes, self.slope, self._at, self._base = lam, np.asarray(X).view(LinearState if state is None else SmallState), p, at, base
        N = Z.T @ (slope @ X) / np.sqrt(p)
        k = abs(J).max() / max(np.abs(N).max(), 1e-300)
        lu = _lu(sp.bmat([[sp.csc_matrix(Z.T @ J @ Z), sp.csc_matrix(k * N)], [sp.csc_matrix(k * N.T), None]]), N.shape[1])
        T, D = {}, np.zeros((m, m, model.n))
        third = lambda a, b: _third(model, at, self._load, a, b)
        for i in range(m):
            for j in range(i, m):
                T[i, j] = T[j, i] = t = third(X[:, i], X[:, j])
                D[i, j] = D[j, i] = Z @ lu.solve(np.r_[-0.5 * (Z.T @ t), np.zeros(m)])[:-m]
        self.second = D
        A, Q = np.zeros((m,) * 3), np.zeros((m,) * 4)
        for i in range(m):
            for j in range(m):
                A[i, j] = T[i, j] @ X / 6
        JD = {(i, j): J @ D[i, j] for i in range(m) for j in range(m)}
        G = np.array([[[[D[i, j] @ JD[k_, l] for l in range(m)] for k_ in range(m)] for j in range(m)] for i in range(m)])
        for i in range(m):
            for j in range(i, m):
                for k_ in range(j, m):
                    q = _fourth(model, at, self._load, X[:, i], X[:, j], X[:, k_]) @ X / 24
                    for a, b_, c in {(i, j, k_), (i, k_, j), (j, i, k_), (j, k_, i), (k_, i, j), (k_, j, i)}:
                        Q[a, b_, c] = q
        self.A, self.B = A, Q - (G + G.transpose(0, 2, 1, 3) + G.transpose(0, 3, 2, 1)) / 6

    @property
    def a(self):
        """Coefficient of the first mode alone.

        Returns
        -------
        float
            In :math:`\\lambda / \\lambda_1 = 1 + a \\xi + b \\xi^2`.
        """
        return float(3 * self.A[0, 0, 0] / (self.slope[0] * self.load_factors[0]))

    @property
    def b(self):
        """Coefficient of the first mode alone.

        Returns
        -------
        float
            In :math:`\\lambda / \\lambda_1 = 1 + a \\xi + b \\xi^2`. If a is not zero, the terms of the change of A along the path are not contained, see :meth:`BranchPoint.expansion`.
        """
        return float(4 * self.B[0, 0, 0, 0] / (self.slope[0] * self.load_factors[0]))

    def displacements(self, xi, load_factor):
        """Displacements for given amplitudes, up to the second order.

        Parameters
        ----------
        xi : array_like
            Amplitudes of the modes, shape (m,).
        load_factor : float
            Load factor.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        x = np.atleast_1d(np.asarray(xi, float))
        d = load_factor * self.linear.d if self.linear is not None else self._at + (load_factor - self._base) * self._rate
        return np.asarray(d) + np.asarray(self.modes) @ x + np.einsum("i,j,ijn->n", x, x, self.second)

    def imperfection(self, shape):
        r"""Coefficients of an imperfection of any shape.

        Parameters
        ----------
        shape : array_like
            Displacements of the control points that change the reference surface, shape (n,).

        Returns
        -------
        numpy.ndarray
            Amplitudes :math:`\bar\xi_i = -r_i / p_i` of the modes with the same effect, shape (m,). For a mode of a plate or cylinder in a membrane state before buckling, this is 1 for the mode itself and 0 for the others.
        """
        s, P = self.model, np.asarray(shape, float).ravel()[:3 * self.model._first[-1]].reshape(-1, 3)
        r = []
        for x in self.modes.T:
            if self.linear is not None:
                g = gr.d_KT(s, None, x, self.linear.d) - gr.d_fext(s, x)
                r.append(np.sum(np.asarray(g.P).reshape(-1, 3) * P))
            else:
                g = gr.d_inner(s, self._at, x) - self._base * gr.d_fext(s, x, self._at)
                r.append(np.sum(np.asarray(g.P).reshape(-1, 3) * P) / self._base)
        return -np.array(r) / self.slope

    def residual(self, xi, load_factor, imperfection=0.0):
        """Derivative of the reduced energy with respect to the amplitudes.

        Parameters
        ----------
        xi : array_like
            Amplitudes, shape (m,).
        load_factor : float
            Load factor.
        imperfection : array_like, optional
            Amplitudes of the imperfection, shape (m,). Zero by default.

        Returns
        -------
        tuple of numpy.ndarray
            The derivative, shape (m,), and the second derivative, shape (m, m).
        """
        x, p = np.atleast_1d(np.asarray(xi, float)), self.slope
        A2, B3 = np.einsum("ijk,k->ij", self.A, x), np.einsum("ijkl,k,l->ij", self.B, x, x)
        return p * ((self.load_factors - load_factor) * x - load_factor * np.asarray(imperfection)) + 3 * A2 @ x + 4 * B3 @ x, np.diag(p * (self.load_factors - load_factor)) + 6 * A2 + 12 * B3

    def path(self, imperfection, most=None, step=0.02, count=2000):
        """Equilibrium path of the reduced energy with an imperfection, from the load factor zero.

        Parameters
        ----------
        imperfection : array_like
            Amplitudes of the modes in the imperfect reference, shape (m,), as from :meth:`imperfection`.
        most : float, optional
            End at this load factor, by default 1.5 times the lowest critical one.
        step : float, optional
            Length of a step, in amplitudes and in parts of the critical load. 0.02 by default.
        count : int, optional
            Largest number of steps. 2000 by default.

        Returns
        -------
        tuple
            Load factors, amplitudes (steps, m), and the load factor at which the path first becomes unstable, a limit or branch point of the reduced energy; None if it does not.
        """
        e, l1 = np.broadcast_to(np.asarray(imperfection, float), (len(self.slope),)), self.load_factors.min()
        most = 1.5 * l1 if most is None else float(most)
        s = 1 / np.sqrt(self.slope * l1)                        # unknowns y = x / s and L / l1 of similar size
        x, L = np.zeros(len(e)), 0.0
        t, X, Ls, crit, low = np.r_[np.zeros(len(e)), 1.0], [x], [0.0], None, 1.0
        for _ in range(count):
            H = self.residual(x, L, e)[1]
            rl = -self.slope * (x + e)
            M = np.vstack([np.c_[H, rl * l1] * s[:, None], t])
            t = la.solve(M, np.r_[np.zeros(len(e)), 1.0])
            t = t / np.linalg.norm(t)
            y, L2 = x + step * t[:-1], L + step * t[-1] * l1
            for _ in range(30):
                r, H = self.residual(y, L2, e)
                M = np.vstack([np.c_[H, -self.slope * (y + e) * l1] * s[:, None], t])
                dz = la.solve(M, -np.r_[r * s, t @ np.r_[y - x, (L2 - L) / l1] - step])
                y, L2 = y + dz[:-1], L2 + dz[-1] * l1
                if np.linalg.norm(dz) < 1e-12:
                    break
            now = np.linalg.eigvalsh(H * s[:, None] * s)[0]
            if crit is None and now <= 0:
                w = low / (low - now)
                crit = L + w * (L2 - L)
                if L2 < L or (t[-1] < 0):                       # a limit point: the top of the parabola through the last states
                    crit = max(L, L2, crit)
            low, x, L = now, y, L2
            X.append(x), Ls.append(L)
            if L >= most or L < 0 or (crit is not None and L < 0.5 * crit):
                break
        return np.array(Ls), np.array(X), crit

    def limit(self, imperfection, step=0.005):
        """Load factor at which the reduced structure with an imperfection first loses its stability.

        Parameters
        ----------
        imperfection : array_like
            As in :meth:`path`.
        step : float, optional
            As in :meth:`path`; the result has an error of the order of its square.

        Returns
        -------
        float or None
            Limit load factor; None if there is none up to 1.5 times the critical load.
        """
        return self.path(imperfection, step=step, count=20000)[2]


def _slope(model, d, lam, rate):
    """Derivative of the tangent stiffness with respect to the load factor along the path, for the rate of the displacements."""
    zero = np.zeros(3 * model._first[-1])
    S = model._csr(model._k.dmatrix(0, d, zero, zero[::3], rate))
    if model.follower:
        S = S - model.calc_KL(d)
    def loads():
        f, r = [l for l in model._load_list() if l[1] == "follower"], 0 * S
        if f:
            r = r + (model._csr(model._k.load_tangent(f, d + rate)) - model._csr(model._k.load_tangent(f, d - rate))) / 2
        return r + model._csr(model._k.dmatrix(0, d, zero, zero[::3], rate, True)) if model._heated() else r
    if model.follower:
        S = S - lam * loads()
    if model._holds:
        with model._constant():
            S = S - loads()
    return S


def _pencil(J, S, k):
    """The k smallest positive mu of (J + mu S) v = 0 for a positive definite J, scaled to v' J v = 1."""
    from .analyses import _structsolve
    _structsolve()
    mu, V = buckling(sp.csr_matrix(J), S, min(k + 3, J.shape[0] - 2))
    if np.iscomplexobj(mu) and np.abs(np.imag(mu)).max() > 1e-8 * np.abs(mu).max():
        raise ValueError(f"complex load factors {mu}: the state is not stable or the loads are not conservative")
    mu, V = np.real(mu), np.real(V)
    keep = np.isfinite(mu)
    mu, V = mu[keep], V[:, keep]
    V = V / np.sqrt(np.abs(np.sum(V * (J @ V), 0)))
    return mu, V


class StateBuckling(Eigenvalues):
    r"""Buckling load factors estimated from a loaded state of a nonlinear path.

    Parameters
    ----------
    shell : Shell or Structure
        Model with its loads.
    k : int
        Number of load factors.
    path : Nonlinear
        A path of the same model.
    step : int, optional
        Number of the step, by default the last one.

    Attributes
    ----------
    values : numpy.ndarray
        Load factors :math:`\lambda + \mu` in increasing order, those above the state first, shape (k,).
    modes : numpy.ndarray
        Modes in the columns, shape (n, k), with :math:`\phi^T J \phi = 1`.
    load_factor : float
        Load factor :math:`\lambda` of the state.

    Raises
    ------
    ValueError
        If the state is not stable, or the loads are not conservative.

    See Also
    --------
    structiga.analyses.Buckling : The estimate from the unloaded shell.
    critical_points : The critical points themselves.

    Notes
    -----
    The tangent stiffness :math:`J` of the state is continued along the tangent of the path, with the exact derivative :math:`J'` with respect to the load factor:

    .. math::

        (J + \mu J')\, \phi = 0, \qquad J' = f_{int}''[\dot d] - K_L - \lambda K_L'[\dot d], \qquad J \dot d = f_{ext} .

    It contains the rotations of the state, unlike linear buckling. The error falls with the square of the distance to the critical load at a branch point. Before a limit point :math:`\dot d` grows without bound and the
    estimate is always below twice the distance. The derivative is that at a fixed load factor of the state, and contains the change of the state and of its tangent by adjoint solutions.
    """

    def __repr__(self):
        return f"StateBuckling(load factors {_few(self.values)})"

    def __init__(self, shell, k, path, step=-1):
        if not isinstance(path, Nonlinear) or path.shell is not shell:
            raise ValueError("state: a path of nonlinear() of the same model is needed, or (path, i) for its step i; for a linear state use buckling() itself. If some loads stay constant while others grow, call hold_loads() after the first ones are added")
        _expandable(shell, "buckling about a loaded state")
        self.shell, self.path, self._step = shell, path, step
        self.load_factor, self.d = lam, d = float(path.load_factors[step]), path.d[step]
        Z, d0 = shell.reduction
        self._J = J = _tangent(shell, d, lam)
        A = sp.csc_matrix(Z.T @ J @ Z)
        _conservative(shell, d, "buckling about a loaded state")
        if _negative(A):
            raise ValueError(f"the state with the load factor {lam:.6g} is not stable: use a state before the first critical point")
        self._lu = _lu(A)
        self.rate = Z @ self._lu.solve(Z.T @ (shell.calc_fext(d) - J @ d0)) + d0
        self._S = _slope(shell, d, lam, self.rate)
        mu, V = _pencil(A, sp.csr_matrix(Z.T @ self._S @ Z), k)
        self._eig, self._all = mu, lam + mu
        self._zero, self._complete = 0.0, len(mu) < k + 3
        self._modes = _modes(shell, V)
        self.modes, self.values = self._modes[:, :k].view(SmallState), self._all[:k]

    def _pair(self, i, j, mean=None):
        s, a, b, mu, lam, d, rate = self.shell, self._modes[:, i], self._modes[:, j], self._eig[i] if mean is None else mean, self.load_factor, self.d, self.rate
        if any(l[1] == "follower" for l in _load_lists(s)):
            raise ValueError("gradients of the buckling load about a loaded state are not available with a pressure that follows the shell; use critical_points(), whose gradients contain it")
        v = _third(s, d, lam, a, b)
        psi = s.reduction[0] @ self._lu.solve(s.reduction[0].T @ v)
        g = gr.d_inner_tangent(s, d, a, b) + mu * gr.d_KT_along(s, d, a, b, rate) - mu * (gr.d_inner_tangent(s, d, psi, rate) - gr.d_fext(s, psi, d))
        if s.follower:                                          # a temperature
            g = g - (lam + mu) * gr.d_KL(s, d, a, b) - (mu * lam) * gr._temperature(s, 4, d, a, b, rate) + (mu * lam) * gr.d_KL(s, d, psi, rate)
        if s._holds:
            with s._constant():
                if s._heated():
                    g = g - mu * gr._temperature(s, 4, d, a, b, rate)
        g = g + self.path.gradient(g.d, self._step)
        J, H = self._J, self._J + mu * self._S
        t = _tilts(s, [(-(H @ b), a), (-(H @ a), b), (-mu * (v - J @ psi), rate), (mu * (J @ rate - s.calc_fext(d)), psi)])
        g = g if t is None else g + t
        g.d = None
        return g

    def _scale(self, i, g):
        g = g * self._eig[i]
        g.value = self._all[i]
        return g


# ---- load-carrying capacity ----
class Knockdown:
    r"""Load-carrying capacity against the amplitude of an imperfection.

    Parameters
    ----------
    amplitudes, reference, points, models : object
        The attributes below.

    Attributes
    ----------
    amplitudes : numpy.ndarray
        Amplitudes of the imperfection.
    load_factors : numpy.ndarray
        Load factors at which the imperfect shells first lose their stability; not a number where they do not up to the end of the path.
    factors : numpy.ndarray
        Knock-down factors, ``load_factors / reference``.
    reference : float
        Critical load factor of the perfect shell.
    points : list
        The critical points: :class:`structiga.analyses.LimitPoint` or :class:`BranchPoint`, None where there is none.
    models : list
        The imperfect models.

    See Also
    --------
    knockdown : Makes it.
    """

    def __init__(self, amplitudes, reference, points, models):
        self.amplitudes, self.reference, self.points, self.models = np.asarray(amplitudes, float), float(reference), points, models
        self.load_factors = np.array([np.nan if p is None else p.load_factor for p in points])
        self.factors = self.load_factors / self.reference

    def gradient(self, i, reference=None):
        """Derivative of a load-carrying capacity, or of the knock-down factor.

        Parameters
        ----------
        i : int
            Number of the amplitude.
        reference : structiga.gradients.ShapeGradient, optional
            Gradient of the critical load factor of the perfect shell, for example ``shell.buckling(1).gradient(0)``: then the result is that of the factor.

        Returns
        -------
        structiga.gradients.ShapeGradient or dict
            Derivatives of the load factor, whose ``parameters`` contain those of the geometry, the sections and the amplitude. With `reference`, a dictionary of the derivatives of the factor with respect to the parameters.

        Raises
        ------
        ValueError
            If there is no critical point for this amplitude.
        """
        if self.points[i] is None:
            raise ValueError(f"the shell with the amplitude {self.amplitudes[i]:.6g} has no critical point on its path")
        g = self.points[i].gradient()
        if reference is None:
            return g
        r = reference.parameters
        return {n: v / self.reference - self.load_factors[i] / self.reference**2 * r.get(n, 0.0) for n, v in g.parameters.items()}


def knockdown(model, shape, amplitudes, reference=None, name="imperfection", initialInc=0.1, maxInc=0.2, most=1.5, method="arc_length_crisfield", normalize=None, **options):
    r"""Load-carrying capacity of a shell with imperfections of growing amplitude.

    Parameters
    ----------
    model : Shell or Structure
        The perfect shell with its loads.
    shape : array_like or callable
        Shape of the imperfection as in ``Shell.imperfect``.
    amplitudes : sequence of float
        Amplitudes, not zero, of any order and sign.
    reference : float, optional
        Critical load factor of the perfect shell. By default the first one of linear buckling.
    name : str, optional
        Name of the amplitude as a design parameter. ``"imperfection"`` by default.
    initialInc, maxInc : float, optional
        First and largest step of the paths, in parts of `reference`: 0.1 and 0.2 by default.
    most : float, optional
        End of the paths in parts of `reference`, 1.5 by default. A shell that is stable up to there has no result.
    method : str, optional
        As in ``Shell.nonlinear``; an arc length method by default.
    normalize : bool, optional
        As in ``Shell.imperfect``.
    **options
        As in ``Shell.nonlinear``.

    Returns
    -------
    Knockdown
        Load factors, knock-down factors, and their gradients with respect to the geometry, the sections and the amplitude.

    Raises
    ------
    ValueError
        If an amplitude is zero, or several modes buckle together on a path.

    Notes
    -----
    The path of every imperfect shell is followed until its tangent stiffness is no longer positive definite, and the critical point is found exactly. This is a limit point, or a branch point if the imperfection keeps a
    symmetry of the shell that the buckling breaks.
    Every amplitude has its own path: a continuation from one critical point to the next would be faster, but could not tell whether another one comes first.
    """
    from .section import Value
    amplitudes = [float(a) for a in np.atleast_1d(np.asarray(amplitudes, float))]
    if not amplitudes or 0.0 in amplitudes:
        raise ValueError(f"amplitudes {amplitudes}: they must not be zero, where the perfect shell has its own critical load")
    if reference is None:
        reference = float(Buckling(model, 1).values[0])
    if not reference > 0:
        raise ValueError(f"the critical load factor {reference:.6g} of the perfect shell is not positive")
    points, models = [], []
    for a in amplitudes:
        m = model.imperfect(shape, Value(a, {name: 1.0}), normalize=normalize)
        opt = {**dict(final_load_factor=None, maxArcLength=1e30), **options}
        stop = _until_unstable(m, most * reference, opt.pop("stop_criterion", None))
        for shorter in (1, 4, 16):
            path = Nonlinear(m, method, dict(opt, initialInc=initialInc / shorter * reference, maxInc=_arc(maxInc / shorter * reference), stop_criterion=stop))
            try:
                with warnings.catch_warnings():             # only the first critical point counts, not where the solver went after it
                    warnings.filterwarnings("ignore", "the path turns", RuntimeWarning)
                    found = critical_points(path, 1)
                break
            except (RuntimeError, ValueError):              # the solver jumped to another path
                if shorter == 16:
                    raise
        p = found[0] if found else None
        if isinstance(p, MultiplePoint):
            raise ValueError(f"amplitude {a:.6g}: {p.count} modes buckle together at the load factor {p.load_factor:.6g} on the path of the imperfect shell. Use a model of one symmetric part, or an imperfection that chooses a mode")
        points.append(p), models.append(m)
    return Knockdown(amplitudes, reference, points, models)


def _until_unstable(model, most, own):
    """Stop criterion of structsolve: only the first critical point is wanted, and the path behind it can be long."""
    Z, d0 = model.reduction

    def stop(an):
        lam = an.increments[-1]
        if lam >= most or len(an.cs) > 1 and lam < an.increments[-2] or len(an.cs) > 500 or own is not None and own(an):
            return True
        return _negative(sp.csc_matrix(Z.T @ _tangent(model, Z @ an.cs[-1] + lam * d0, lam) @ Z)) > 0
    return stop


def _arc(inc):
    return float(np.sqrt(2) * inc) if inc else inc              # arc length of a step of the load factor `inc` in the linear range
