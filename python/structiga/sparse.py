"""Direct solution of the sparse equations of all analyses, by the factorisation in the kernel."""
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import _core

_patterns = OrderedDict()                                       # the last orderings, by a number made of the pattern
KEPT, GOOD = 6, 1e-11                                           # patterns that are kept; backward error that needs no further step


def _symbolic(A, last):
    key = A.shape[0], A.nnz, last, hash(A.indptr.tobytes()), hash(A.indices.tobytes())
    found = _patterns.get(key)
    if found is None:
        found = _patterns[key] = _core.SparsePattern(A.indptr, A.indices, last)
        while len(_patterns) > KEPT:
            _patterns.popitem(last=False)
    _patterns.move_to_end(key)
    return found


def _canonical(A):
    """Columns with sorted rows, a symmetric pattern and a complete diagonal, and the entries of the transposed matrix in the same places, or None for a symmetric one."""
    A = sp.csc_matrix(A)
    if not A.has_sorted_indices or not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    T = A.T.tocsc()
    same = np.array_equal(A.indptr, T.indptr) and np.array_equal(A.indices, T.indices)
    if not same or np.count_nonzero(A.indices == np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))) < A.shape[0]:
        one = sp.csc_matrix((np.ones(A.nnz), A.indices, A.indptr), A.shape)
        full = one + one.T + sp.identity(A.shape[0], format="csc")
        full.sort_indices()
        full.data[:] = 0
        A = _spread(A, full)
        T = A.T.tocsc()
    scale = abs(A.data).max(initial=0.0)
    return A, None if abs(A.data - T.data).max(initial=0.0) <= 1e-13 * scale else T.data


def _spread(A, full):
    """The entries of A in the larger pattern of `full`."""
    n = A.shape[0]
    column = lambda M: np.repeat(np.arange(n, dtype=np.int64), np.diff(M.indptr)) * n + M.indices
    data = np.zeros(full.nnz)
    data[np.searchsorted(column(full), column(A))] = A.data
    return sp.csc_matrix((data, full.indices, full.indptr), A.shape)


class Factor:
    r"""Factors of a sparse regular matrix.

    Parameters
    ----------
    A : sparse matrix, shape (n, n)
        Real matrix. Symmetric ones take half the time and memory.
    last : int, default 0
        Number of rows and columns at the end that border the matrix. They are eliminated last, so they do not spoil the ordering.
    pivoting : bool, default True
        Choose pivots in the last block. Then a matrix whose leading part is singular, as that of a bordered system at a critical point, is solved accurately. Without it, `negative` is known.

    Attributes
    ----------
    negative : int or None
        Number of negative eigenvalues of a symmetric matrix, by Sylvester's law of inertia; None if pivots were chosen or the matrix is not symmetric.
    smallest : float
        Smallest ratio of a pivot to the entry of the matrix in its place.
    fallback : bool
        Whether SuperLU of SciPy had to take over, because the factors were not accurate.

    Raises
    ------
    RuntimeError
        If an entry is not finite, or the matrix is singular.

    Notes
    -----
    The matrix is written as :math:`P A P^T = L D U` with unit triangles; :math:`U = L^T` if it is symmetric. The order `P` comes from nested dissection [1]_: a small set of nodes divides the shell into two parts, which are divided again, and
    each set is eliminated after its parts. For a shell with n unknowns the factors have about n log n entries, and the work grows with n^(3/2). The separators come from a multilevel search with the improvement of Fiduccia and Mattheyses.
    The factorisation is multifrontal [2]_: groups of columns are dense blocks, which use the vector units and the caches well, and threads work on independent parts of the tree. The ordering is kept for the last matrices, so matrices with an equal pattern, as in Newton's method, need only the numbers.

    Pivots are the diagonal entries, in the order of `P`. For positive definite matrices this is always stable. For others a small pivot can lose digits, therefore every solution is checked by its backward error
    and refined, and SuperLU, which exchanges rows, takes over if that does not help.

    References
    ----------
    .. [1] A. George, "Nested dissection of a regular finite element mesh", *SIAM Journal on Numerical Analysis* 10 (1973) 345-363. doi:10.1137/0710032
    .. [2] I. S. Duff and J. K. Reid, "The multifrontal solution of indefinite sparse symmetric linear equations", *ACM Transactions on Mathematical Software* 9 (1983) 302-325. doi:10.1145/356044.356047
    """

    def __init__(self, A, last=0, pivoting=True):
        self.A, transposed = _canonical(A)
        if not np.all(np.isfinite(self.A.data)):
            raise RuntimeError("the matrix of the equations has entries that are not finite: the iteration diverged")
        self.shape, self.symmetric, self.fallback, self._size, self._lu = self.A.shape, transposed is None, False, None, None
        try:
            self._f = _core.SparseFactor(_symbolic(self.A, last), self.A.data, transposed, pivoting)
        except RuntimeError:
            self._f = None
            self._other()                                       # raises an error if the matrix is singular
        self.smallest = 0.0 if self._f is None else self._f.smallest
        self.negative = self._f.negative if self._f is not None and self.symmetric and not pivoting else None

    @property
    def pivots(self):
        """The diagonal D in the order of the unknowns; their signs are those of the eigenvalues if the matrix is symmetric and no pivots were chosen."""
        return self._f.pivots

    @property
    def sign(self):
        """Sign of the determinant."""
        return self._f.sign

    def _other(self):
        if self._lu is None:
            self._lu, self.fallback = splu(self.A), True
        return self._lu

    def once(self, b, trans="N"):
        """Solution without the check, for iterations that check their results themselves. Several right-hand sides are columns."""
        b = np.asarray(b, float)
        if self.fallback:
            return self._other().solve(b, trans)
        return self._f.solve(b[None], trans != "N")[0] if b.ndim == 1 else self._f.solve(np.ascontiguousarray(b.T), trans != "N").T

    def flexibility(self, at):
        """Rows and columns of the inverse matrix, for the unknowns with the numbers `at`: the displacements there by unit forces there. Needs factors without pivoting."""
        if self.fallback:
            E = np.zeros((self.shape[0], len(at)))
            E[at, np.arange(len(at))] = 1.0
            return self._other().solve(E)[at]
        return self._f.flexibility(at)

    def solve(self, b, trans="N"):
        """Solution of A x = b, or of A' x = b with trans = "T", with the smallest backward error that refinement gives."""
        b = np.asarray(b, float)
        if self.fallback or not b.size:
            return self._other().solve(b, trans) if b.size else b.copy()
        if self._size is None:
            self._size = abs(self.A)
        M, S = (self.A, self._size) if trans == "N" or self.symmetric else (self.A.T, self._size.T)

        def error(x):
            if not np.all(np.isfinite(x)):
                return None, np.inf
            r, s = b - M @ x, S @ np.abs(x) + np.abs(b)
            # rows that are far smaller than the others count by the size of the largest one
            return r, float(np.max(np.abs(r) / np.maximum(s, 1e-10 * s.max() + 1e-300)))
        x = self.once(b, trans)
        r, e = error(x)
        for _ in range(4):
            if not GOOD < e < np.inf:
                break
            y = x + self.once(r, trans)
            r_y, e_y = error(y)
            if not e_y < e:
                break
            slow, x, r, e = e_y > 0.1 * e, y, r_y, e_y
            if slow:
                break
        if e > 1e-8:                                            # too small pivots
            y = self._other().solve(b, trans)
            if not error(y)[1] < e:
                self.fallback = False
                return x
            return y
        return x
