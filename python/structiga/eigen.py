"""Eigenvalues of buckling and vibration near a good shift, each result confirmed by the law of inertia."""
import contextlib
import importlib

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .sparse import Factor

DENSE = 400                                                     # smaller matrices are left to structsolve


class _AsSuperLU:
    """A factorisation with the attributes of SuperLU that structsolve reads: `solve`, and the signs of the determinant and of the pivots."""

    def __init__(self, A, counting):
        self.f, n = Factor(A, pivoting=not counting), A.shape[0]
        self.shape, self.perm_r, self.perm_c, self.nnz = A.shape, np.arange(n), np.arange(n), 0
        diagonal = np.ones(n)
        if counting:
            diagonal = self.f.pivots
        else:
            diagonal[0] = self.f.sign
        self.U = sp.diags(diagonal, format="csc")

    def solve(self, b, trans="N"):
        return self.f.solve(b, "N" if trans == "N" else "T")


def _splu(A, permc_spec=None, diag_pivot_thresh=None, **options):
    """In the place of `splu` in structsolve. A matrix that the kernel does not take goes to SuperLU with the options of the call."""
    if not np.iscomplexobj(A) and A.shape[0] > DENSE:
        try:
            f = _AsSuperLU(sp.csc_matrix(A), diag_pivot_thresh == 0)
            if not f.f.fallback:
                return f
        except RuntimeError:
            pass                                                # SuperLU decides whether the matrix is singular, with the messages that structsolve knows
    given = dict(permc_spec=permc_spec, diag_pivot_thresh=diag_pivot_thresh, **options)
    return spla.splu(sp.csc_matrix(A), **{k: v for k, v in given.items() if v is not None})


def _spsolve(A, b, **options):
    return spla.spsolve(A, b, **options) if A.shape[0] <= DENSE or options or np.iscomplexobj(A) or np.iscomplexobj(b) else _splu(A).solve(b)


@contextlib.contextmanager
def fast_solver():
    """The factorisation of the kernel in structsolve, for the time of one analysis."""
    modules = [importlib.import_module("structsolve." + n) for n in ("arpackutils", "freq", "linear_buckling", "static")]      # some of the functions have the names of their modules
    old = [(m, n, getattr(m, n)) for m in modules for n in ("splu", "spsolve") if hasattr(m, n)]
    for m, n, _ in old:
        setattr(m, n, _splu if n == "splu" else _spsolve)
    try:
        yield
    finally:
        for m, n, f in old:
            setattr(m, n, f)


def _symmetric(A):
    return abs(A - A.T).max() <= 1e-12 * abs(A).max()


def _gap(e, k):
    """A number between two neighbours in the increasing list e, behind the k-th at least, where their relative distance is largest; and how many are below."""
    d = (e[1:] - e[:-1]) / np.abs(e[1:])
    i = k - 1 + int(np.argmax(d[k - 1:]))
    return (0.5 * (e[i] + e[i + 1]), i + 1) if d[i] > 1e-7 else (None, 0)


def _checked(A, B, e, V, tol=1e-7):
    """Whether A x + e B x = 0 holds for each pair, to the part `tol` of the terms or to their rounding. In fine meshes of thin shells A x is what is left of terms that are 1e9 times larger, so the first alone cannot be reached."""
    size = lambda x: np.linalg.norm(x, axis=0)
    a, b = A @ V, (B @ V) * e
    return bool(np.all(size(a + b) <= np.maximum(tol * (size(a) + size(b)), 1e-14 * size(abs(A) @ np.abs(V)))))


def _polished(f, K, B, V):
    """Modes after one more step of the iteration with the block of all, and their quotients of Rayleigh -x'Kx / x'Bx. The factors f of K + shift B are used with refinement: without it the error of the solutions stays in the modes."""
    Y = -(B @ V)                                                # not K V: with it the high modes, in which the errors are, would hardly fade
    X = f.once(Y)
    for _ in range(2):
        X = X + f.once(Y - f.A @ X)
    X = X / np.sqrt(np.sum(X * (K @ X), 0))
    mu, W = la.eigh(-X.T @ (B @ X), X.T @ (K @ X))
    o = np.argsort(np.where(mu > 0, -mu, np.inf))
    return 1 / mu[o], X @ W[:, o]


def frequencies(K, M, m):
    r"""The m lowest eigenvalues :math:`\omega^2` of :math:`K x = \omega^2 M x` and their modes.

    Notes
    -----
    The method of Lanczos with the factors of K, that is with the shift zero, because the lowest values are wanted. The number of eigenvalues below a value between two results is the number of negative pivots of
    :math:`K - \sigma M`: it shows that none is missing. If K is not positive definite, as for a shell without supports, or a check fails, structsolve takes over with its own strategies."""
    n = K.shape[0]
    if n > DENSE and m < n // 10 and _symmetric(K) and _symmetric(M):
        try:
            f = Factor(K, pivoting=False)
            if f.negative == 0 and not f.fallback and f.smallest > 1e-11:
                e, V = spla.eigsh(K, m + 1, M, 0.0, "LM", v0=np.random.default_rng(0).standard_normal(n), ncv=max(2 * m + 6, 24), OPinv=spla.LinearOperator((n, n), f.once, dtype=float))
                o = np.argsort(e)
                e, V = e[o], V[:, o]
                if not _checked(K, -M, e, V):
                    e, V = _polished(f, K, -M, V)
                shift, below = _gap(e, max(m - 3, 1))
                if shift is not None and _checked(K, -M, e, V) and Factor(K - shift * M, pivoting=False).negative == below:
                    V = V[:, :m]
                    return np.sum(V * (K @ V), 0) / np.sum(V * (M @ V), 0), V      # the quotients of Rayleigh have the square of the error of the modes
        except (RuntimeError, spla.ArpackError, ValueError):        # LinAlgError is a ValueError: numbers that are not finite, or a singular K whose rounding looks definite
            pass
    from structsolve import freq
    with fast_solver():
        lam, V = freq(K, M, num_eigvalues=m, silent=True, symmetric=True, sort=False)
    return -np.real(lam), np.real(V)


def buckling(K, G, m, factor=None):
    r"""The m lowest positive load factors of :math:`(K + \lambda G) x = 0` and their modes; if there are fewer, those of structsolve, with negative ones.

    Parameters
    ----------
    K, G : sparse matrix
        Stiffness and geometric stiffness.
    m : int
        Number of load factors.
    factor : Factor, optional
        Factors of K that are known already.

    Notes
    -----
    Some steps of the method of Lanczos with the factors of K give an upper bound of the lowest load factor that is close to it. The shift :math:`\sigma` lies below. With :math:`\theta = \lambda / (\lambda - \sigma)` the
    problem :math:`(K + \sigma G)^{-1} K x = \theta x` has the wanted load factors as its largest eigenvalues, far apart from each other. The matrix :math:`K + \sigma G` has as many negative pivots as there are load factors between 0 and
    :math:`\sigma`, so two factorisations show that the results are the lowest ones and that none is missing."""
    n = K.shape[0]
    if n > DENSE and m < n // 10 and _symmetric(G):
        try:
            f = factor if factor is not None else Factor(K, pivoting=False)
            rng = np.random.default_rng(0)
            if f.negative == 0 and not f.fallback:
                rough = _largest(f.once, K, -G, rng.standard_normal(n), 30)
                shift = 0.9 / rough if rough > 0 else None
                for _ in range(4 if shift else 0):
                    s = Factor(K + shift * G, pivoting=False)
                    if s.negative == 0:
                        break
                    shift *= 0.7
                if shift and s.negative == 0 and not s.fallback:
                    t, V = spla.eigsh(K, m + 1, -G, shift, "LA", v0=rng.standard_normal(n), ncv=max(2 * m + 6, 24), mode="buckling", OPinv=spla.LinearOperator((n, n), s.once, dtype=float))
                    o = np.argsort(np.where(t > 0, t, np.inf))
                    e, V = t[o], V[:, o]
                    if np.all(e > 0) and not _checked(K, G, e, V):
                        e, V = _polished(s, K, G, V)
                    if np.all(e > 0):
                        top, below = _gap(e, max(m - 3, 1))
                        if top is not None and _checked(K, G, e, V) and Factor(K + top * G, pivoting=False).negative == below:
                            V = V[:, :m]                        # the quotients of Rayleigh have the square of the error of the modes: the last digits that the shift has cost come back
                            return -np.sum(V * (K @ V), 0) / np.sum(V * (G @ V), 0), V
        except (RuntimeError, spla.ArpackError, ValueError):        # LinAlgError is a ValueError: numbers that are not finite, or a singular K whose rounding looks definite
            pass
    from structsolve import lb
    with fast_solver():
        return lb(K, G, num_eigvalues=m, silent=True)


def _largest(solve, K, B, x, steps):
    """Largest Ritz value of inv(K) B in the product of K after some steps of Lanczos with full orthogonalisation: a lower bound of the largest eigenvalue."""
    x = solve(K @ x)
    X, a, b = [x / np.sqrt(x @ (K @ x))], [], []
    KX = [K @ X[0]]
    for i in range(steps):
        y = solve(B @ X[i])
        a.append(y @ KX[i])
        Q, KQ = np.array(X), np.array(KX)
        for _ in range(2):
            y = y - Q.T @ (KQ @ y)
        z = K @ y
        b.append(np.sqrt(max(y @ z, 0.0)))
        if b[-1] <= 1e-10 * max(np.abs(a)):
            break
        X.append(y / b[-1])
        KX.append(z / b[-1])
    T = np.diag(a) + np.diag(b[:len(a) - 1], 1) + np.diag(b[:len(a) - 1], -1)
    return float(np.linalg.eigvalsh(T)[-1])
