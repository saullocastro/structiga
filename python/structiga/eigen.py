"""Eigenvalues of buckling and vibration near a good shift, each result confirmed by the law of inertia."""
import contextlib
import importlib

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import _core
from .sparse import Factor, times

DENSE = 400                                                     # smaller matrices are left to structsolve
BLOCK = 4                                                       # vectors that go through the factors together: hardly dearer than one, and they need half as many steps


class _AsSuperLU:
    """A factorisation with the attributes of SuperLU that structsolve reads: `solve`, and the signs of the determinant and of the pivots."""

    def __init__(self, A, counting):
        self.f, n = Factor(A, pivoting=not counting and not np.all(A.diagonal())), A.shape[0]      # borders have zeros on the diagonal; without them pivots bring nothing, and symmetric factors take half the time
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


def _lanczos(solve, K, B, m, start=None, most=240, tol=1e-11):
    r"""The m largest eigenvalues of :math:`K^{-1} B` and their vectors, by the method of Lanczos with blocks, or None and the vectors so far if `most` vectors do not suffice.

    `solve` applies the inverse of K. K must be positive definite: the vectors are orthogonal in its product, each to all others. `start`: vectors to begin with, as the modes of a similar structure; random ones by default.
    A vector is accepted if its residual in the norm of K is below `tol` of its eigenvalue, or below the rounding of the largest one. At the last step 1e-7 is enough: the callers check the residuals."""
    n = K.shape[0]
    W = solve(times(B, np.random.default_rng(0).standard_normal((n, BLOCK)))) if start is None else np.array(start, float)
    Q, KQ, T, k, C = np.empty((n, most)), np.empty((n, most)), np.zeros((most, most)), 0, None
    while True:
        first = W
        W = _core.project(Q, k, W, _core.project(KQ, k, W))
        KW = times(K, W)                                        # B Q less its part along Q would do without rounding; with it the iteration comes to a halt before it is accurate
        for _ in range(4):
            c = _core.project(Q, k, KW)
            W, KW = _core.project(Q, k, W, c), _core.project(KQ, k, KW, c)
            e, V = la.eigh(W.T @ KW)
            keep = e > 1e-13 * e[-1]                            # vectors that are combinations of the others bring nothing
            if not e[-1] > 0:
                raise RuntimeError("the matrix is not positive definite")
            R = V[:, keep] / np.sqrt(e[keep])
            W, KW = W @ R, KW @ R
            if e[keep][0] > .2 * e[-1]:                         # else the division made rounding larger: with 1e-4 here, residuals of the modes three times as large were seen
                break
        if k:
            C = KW.T @ first                                    # what is left of K^-1 B Q outside of Q
            t, S = la.eigh(T[:k, :k])
            o = np.argsort(-t)[:m]
            rest = np.linalg.norm(C @ S[k - C.shape[1]:k][:, o], axis=0)
            if k >= m and np.all(rest <= np.maximum((tol if k + W.shape[1] <= most else 1e-7) * np.abs(t[o]), 1e-14 * np.abs(t).max())):
                # Two more steps take away what rounding left of the high modes, which K makes large in the residual. The error of the last one is refined with a residual in twice the precision, because the small membrane displacements meet the
                # largest entries of K. What each vector has of the lower modes has grown by the ratio of the eigenvalues: the small problem in the space of the vectors separates them again, with K X = Y
                Y = times(B, solve(times(B, Q[:, :k] @ S[:, o])) / t[o])
                X = solve(Y)
                X = X + solve(np.stack([_core.residual(K.indptr, K.indices, K.data, x, y) for x, y in zip(X.T, Y.T)], 1))
                G, H = X.T @ Y, X.T @ times(B, X)
                t, S = la.eigh((H + H.T) / 2, (G + G.T) / 2)
                return t[::-1], X @ S[:, ::-1]
        p = W.shape[1]
        if k + p > most:
            return None, Q[:, :k] @ S[:, o]
        Q[:, k:k + p], KQ[:, k:k + p] = W, KW
        BQ, k = times(B, W), k + p
        T[:k, k - p:k] = _core.project(Q, k, BQ)
        T[k - p:k, :k] = T[:k, k - p:k].T
        W = solve(BQ)


def frequencies(K, M, m):
    r"""The m lowest eigenvalues :math:`\omega^2` of :math:`K x = \omega^2 M x` and their modes.

    Parameters
    ----------
    K, M : sparse matrix
        Stiffness and mass, symmetric, shape (n, n).
    m : int
        Number of eigenvalues.

    Returns
    -------
    values : numpy.ndarray
        Squares of the angular frequencies, shape (m,).
    modes : numpy.ndarray
        Shape (n, m).

    Notes
    -----
    The method of Lanczos with blocks of vectors [1]_ and the factors of K, that is with the shift zero, because the lowest values are wanted. The number of eigenvalues below a value between two results is the number of negative pivots of
    :math:`K - \sigma M`: it shows that none is missing. If K is not positive definite, as for a shell without supports, or a check fails, structsolve takes over with its own strategies.

    References
    ----------
    .. [1] R. G. Grimes, J. G. Lewis and H. D. Simon, "A shifted block Lanczos algorithm for solving sparse symmetric generalized eigenproblems", *SIAM Journal on Matrix Analysis and Applications* 15 (1994) 228-272. doi:10.1137/S0895479888151111
    """
    n = K.shape[0]
    if n > DENSE and m < n // 10 and _symmetric(K) and _symmetric(M):
        try:
            f = Factor(K, pivoting=False)
            if f.negative == 0 and not f.fallback and f.smallest > 1e-11:
                t, V = _lanczos(f.once, K, M, m + 1, most=max(240, 12 * m))
                if t is None:
                    raise RuntimeError("no convergence")
                e = 1 / t
                if not _checked(K, -M, e, V):
                    e, V = _polished(f, K, -M, V)
                shift, below = _gap(e, max(m - 3, 1))
                if shift is not None and _checked(K, -M, e, V) and Factor(K - shift * M, pivoting=False, like=f).negative == below:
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

    Returns
    -------
    values : numpy.ndarray
        Load factors, shape (m,).
    modes : numpy.ndarray
        Shape (n, m).

    Notes
    -----
    The method of Lanczos with blocks and the factors of K finds the largest eigenvalues :math:`1 / \lambda` of :math:`-K^{-1} G`; a static solution has these factors already. If the load factors are so close to each other that this takes too long, a
    shift :math:`\sigma` just below the lowest one is used: with :math:`\theta = \lambda / (\lambda - \sigma)` the problem :math:`(K + \sigma G)^{-1} K x = \theta x` has the wanted load factors as its largest eigenvalues, far apart from each other.
    The matrix :math:`K + \sigma G` has as many negative pivots as there are load factors between 0 and :math:`\sigma`. A factorisation between two of the results shows that they are the lowest ones and that none is missing."""
    n = K.shape[0]
    if n > DENSE and m < n // 10 and _symmetric(G):
        try:
            f = factor if factor is not None else Factor(K, pivoting=False)
            if f.negative == 0 and not f.fallback:
                t, V = _lanczos(f.once, K, -G, m + 1, most=max(160, 12 * m))
                if t is None:                                   # load factors close to each other: a shift just below them takes them apart, and the vectors so far are a good start
                    mu = la.eigvalsh(V.T @ (-G @ V), V.T @ (K @ V))[-1]
                    shift = 0.9 / mu if mu > 0 else None
                    for _ in range(4 if shift else 0):
                        s = Factor(K + shift * G, pivoting=False, like=f)
                        if s.negative == 0:
                            break
                        shift *= 0.7
                    if shift and s.negative == 0 and not s.fallback:
                        t, V = _lanczos(s.once, sp.csr_matrix(K + shift * G), K, m + 1, V, most=max(400, 16 * m))
                        e = None if t is None else shift * t / (t - 1)
                else:
                    e = 1 / t
                if t is not None:
                    if np.all(e > 0) and not _checked(K, G, e, V):
                        e, V = _polished(f, K, G, V)
                    if np.all(e > 0):
                        top, below = _gap(e, max(m - 3, 1))
                        if top is not None and _checked(K, G, e, V) and Factor(K + top * G, pivoting=False, like=f).negative == below:
                            V = V[:, :m]                        # the quotients of Rayleigh have the square of the error of the modes: the last digits that the shift has cost come back
                            return -np.sum(V * (K @ V), 0) / np.sum(V * (G @ V), 0), V
        except (RuntimeError, spla.ArpackError, ValueError):        # LinAlgError is a ValueError: numbers that are not finite, or a singular K whose rounding looks definite
            pass
    from structsolve import lb
    with fast_solver():
        return lb(K, G, num_eigvalues=m, silent=True)
