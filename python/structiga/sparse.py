"""Direct solution of the sparse equations of all analyses, by the factorisation in the kernel."""
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import _core

_patterns = OrderedDict()                                       # the last orderings, by a number made of the pattern
KEPT, GOOD = 6, 1e-11                                           # patterns that are kept; backward error that needs no further step


def _symbolic(A, last, like=None):
    """The ordering of the pattern and its key. `like`: those of a matrix with nearly the same pattern, whose order is taken if it needs hardly more work here than there. It is a part of the key: the order never depends on what was solved before."""
    key = A.shape[0], A.nnz, last, hash(A.indptr.tobytes()), hash(A.indices.tobytes())
    if like is not None and like[1] != key and like[0].order.size == A.shape[0]:
        key = key + (like[1],)
    else:
        like = None
    found = _patterns.get(key)
    if found is None:
        if like is not None:
            found = _core.SparsePattern(A.indptr, A.indices, last, like[0].order)
        if found is None or found.work > 1.15 * like[0].work:   # in a flat shell K does not couple membrane and bending, K + lambda G does: the order of the one is five times as dear for the other
            found = _core.SparsePattern(A.indptr, A.indices, last)
        _patterns[key] = found
        while len(_patterns) > KEPT:
            _patterns.popitem(last=False)
    _patterns.move_to_end(key)
    return found, key


def times(A, V):
    """The product A V with a square matrix in rows and vectors in columns, by all threads."""
    return _core.sparse_times(A.indptr, A.indices, A.data, V)


def _canonical(A):
    """Columns with sorted rows, a symmetric pattern and a complete diagonal, and the entries of the transposed matrix in the same places, or None for a symmetric one."""
    turned = A.format == "csr" and A.has_canonical_format      # its arrays are those of the transposed matrix in columns: one pass turns them
    if turned:
        A = sp.csc_matrix((A.data, A.indices, A.indptr), A.shape[::-1])
    else:
        A = sp.csc_matrix(A)
        if not A.has_canonical_format:
            A = A.copy()
            A.sum_duplicates()
    same, scale, apart, T = _core.sparse_compare(A.indptr, A.indices, A.data, turned)
    if not same:
        p, a, x, T, scale, apart = _core.sparse_complete(A.indptr, A.indices, A.data)
        A, T = sp.csc_matrix((x[:p[-1]], a[:p[-1]], p), A.shape), T[:p[-1]]
    symmetric = apart <= 1e-13 * scale
    if turned:
        A, T = sp.csc_matrix((T, A.indices, A.indptr), A.shape), A.data
    elif same and not symmetric:
        T = _core.sparse_compare(A.indptr, A.indices, A.data, True)[3]
    return A, None if symmetric else T


def reduced(Z, K):
    """The product Z' K Z in rows. If Z only selects unknowns and scales them, as without constraints, it is a copy. Entries that are zero are left out."""
    Z, K = sp.csr_matrix(Z), sp.csr_matrix(K)
    first, count = Z.indptr[:-1], np.diff(Z.indptr)
    if K.nnz >= 2**31 or count.max(initial=0) > 1 or np.bincount(Z.indices, minlength=1).max() > 1:
        r = sp.csr_matrix(_core.sparse_triple(Z.indptr, Z.indices, Z.data, K.indptr, K.indices, K.data, Z.shape[1]), shape=(Z.shape[1],) * 2)
        r.has_canonical_format = True
        return r
    to, z = np.full(Z.shape[0], -1, np.int32), np.zeros(Z.shape[0])
    on = count > 0
    to[on], z[on] = Z.indices[first[on]], Z.data[first[on]]
    return sp.csr_matrix(_core.sparse_select(K.indptr, K.indices, K.data, to, z, Z.shape[1]), shape=(Z.shape[1],) * 2)


class Factor:
    r"""Factors of a sparse regular matrix.

    Parameters
    ----------
    A : sparse matrix, shape (n, n)
        Real matrix. Symmetric ones take half the time and memory.
    last : int, optional
        0 by default. Number of rows and columns at the end that border the matrix. They are eliminated last, so they do not spoil the ordering.
    pivoting : bool, optional
        True by default: choose pivots in the last block. Then a matrix whose leading part is singular, as that of a bordered system at a critical point, is solved accurately. Without it, `negative` is known.
    like : Factor, optional
        Factors of a matrix with nearly the same pattern. Their order is used if it suits.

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

    def __init__(self, A, last=0, pivoting=True, like=None):
        self.A, transposed = _canonical(A)
        if not np.all(np.isfinite(self.A.data)):
            raise RuntimeError("the matrix of the equations has entries that are not finite: the iteration diverged")
        self.shape, self.symmetric, self.fallback, self._size, self._lu = self.A.shape, transposed is None, False, None, None
        self._pattern = _symbolic(self.A, last, None if like is None else like._pattern)
        try:
            self._f = _core.SparseFactor(self._pattern[0], self.A.data, transposed, pivoting)
        except RuntimeError:
            self._f = None
            self._other()                                       # raises an error if the matrix is singular
        self.smallest = 0.0 if self._f is None else self._f.smallest
        self.negative = self._f.negative if self._f is not None and self.symmetric and not pivoting else None

    @property
    def pivots(self):
        """The diagonal D in the order of the unknowns; their signs are those of the eigenvalues if the matrix is symmetric and no pivots were chosen.

        Returns
        -------
        numpy.ndarray
            Shape (n,).
        """
        return self._f.pivots

    @property
    def sign(self):
        """Sign of the determinant.

        Returns
        -------
        int
            1 or -1.
        """
        return self._f.sign

    def _other(self):
        if self._lu is None:
            self._lu, self.fallback = splu(self.A), True
        return self._lu

    def once(self, b, trans="N"):
        """Solution without the check, for iterations that check their results themselves.

        Parameters
        ----------
        b : array_like
            Right-hand side, shape (n,), or several as columns, shape (n, m).
        trans : str, optional
            "N" by default; "T" solves with the transposed matrix.

        Returns
        -------
        numpy.ndarray
            Solution in the shape of `b`.
        """
        b = np.asarray(b, float)
        if self.fallback:
            return self._other().solve(b, trans)
        return self._f.solve(b[None], trans != "N")[0] if b.ndim == 1 else self._f.solve(np.ascontiguousarray(b.T), trans != "N").T

    def flexibility(self, at):
        """Rows and columns of the inverse matrix for some unknowns: the displacements there by unit forces there.

        Parameters
        ----------
        at : numpy.ndarray of int
            Numbers of the k unknowns. The factors must be made without pivoting.

        Returns
        -------
        numpy.ndarray
            Shape (k, k).
        """
        if self.fallback:
            E = np.zeros((self.shape[0], len(at)))
            E[at, np.arange(len(at))] = 1.0
            return self._other().solve(E)[at]
        return self._f.flexibility(at)

    def solve(self, b, trans="N"):
        """Solution of A x = b with the smallest backward error that refinement gives.

        Parameters
        ----------
        b : array_like
            Right-hand side, shape (n,), or several as columns, shape (n, m).
        trans : str, optional
            "N" by default; "T" solves with the transposed matrix.

        Returns
        -------
        numpy.ndarray
            Solution in the shape of `b`.
        """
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
