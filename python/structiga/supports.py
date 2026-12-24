"""Linear constraints of the displacements: from rows C d = lambda c to d = Z q + lambda d0."""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def reduce(C, c, n):
    r"""Solve linear constraints for a basis of the free displacements.

    Parameters
    ----------
    C : scipy.sparse.spmatrix
        Constraints, shape (m, n).
    c : numpy.ndarray
        Right-hand sides, shape (m,).
    n : int
        Number of displacements.

    Returns
    -------
    tuple
        `Z` (sparse, n by number of free displacements) and `d0` with :math:`C Z = 0` and :math:`C d_0 = c`.

    Raises
    ------
    ValueError
        If constraints contradict each other.

    Notes
    -----
    Constraints that share no displacement are independent, so the rows are split into connected groups. In each group, a QR decomposition with
    column pivoting chooses the displacements to be eliminated and finds redundant rows.
    """
    C = sp.csr_matrix(C)
    C.eliminate_zeros()
    d0, fixed, rows, cols, vals = np.zeros(n), np.zeros(n, bool), [], [], []
    count = np.diff(C.indptr)
    if np.any((count == 0) & (c != 0)):
        raise ValueError("a constraint without displacements has a value that is not zero")
    scale = np.abs(C.data).max() if C.nnz else 1.0
    g = connected_components(sp.bmat([[None, C], [C.T, None]]), directed=False)[1][:C.shape[0]] if C.nnz else np.zeros(C.shape[0], int)
    order = np.argsort(g, kind="stable")
    order = order[count[order] > 0]
    for r in np.split(order, np.flatnonzero(np.diff(g[order])) + 1):
        if len(r) == 0:
            continue
        k = np.unique(np.concatenate([C.indices[C.indptr[i]:C.indptr[i + 1]] for i in r]))
        if len(k) == 1:                                         # one displacement, the usual case
            a = C.data[C.indptr[r]]
            v = c[r] / a
            if np.ptp(v) > 1e-9 * np.abs(v).max():
                raise ValueError(f"displacement {k[0]} is given different values: {v}")
            fixed[k], d0[k] = True, v[0]
            continue
        A = C[r][:, k].toarray()
        Q, R, piv = la.qr(A, pivoting=True, mode="economic")
        rank = int(np.sum(np.abs(np.diag(R)) > 1e-10 * max(abs(R[0, 0]), 1e-14 * scale)))
        y = Q.T @ c[r]
        if np.linalg.norm(Q[:, :rank] @ y[:rank] - c[r]) > 1e-9 * np.linalg.norm(c[r]):
            raise ValueError(f"the constraints on the displacements {k[:6]}... contradict each other")
        s, f = k[piv[:rank]], k[piv[rank:]]
        fixed[s], d0[s] = True, la.solve_triangular(R[:rank, :rank], y[:rank])
        if len(f):
            G = -la.solve_triangular(R[:rank, :rank], R[:rank, rank:])
            i, j = np.nonzero(np.abs(G) > 1e-14)
            rows.append(s[i]), cols.append(f[j]), vals.append(G[i, j])
    free = np.flatnonzero(~fixed)
    num = np.full(n, -1)
    num[free] = np.arange(len(free))
    r, k, v = (np.concatenate(z) if z else np.zeros(0, int) for z in (rows, cols, vals))
    Z = sp.csr_matrix((np.r_[np.ones(len(free)), v], (np.r_[free, r], np.r_[num[free], num[k.astype(int)]])), shape=(n, len(free)))
    return Z, d0
