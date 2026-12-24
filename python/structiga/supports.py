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


class Tilt:
    r"""Condition of a clamped edge: the normal, or with transverse shear the director, keeps its direction.

    Parameters
    ----------
    shell : Shell
        The shell.
    edge : str
        Name of the edge, which must be fixed.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        Coefficients, one row per Greville point of the edge, scaled to the largest entry 1.

    Notes
    -----
    The rows are :math:`c = (a_1 - A_1) \cdot A_3 - \gamma_1`, with :math:`a_1` across the edge and without :math:`\gamma_1` in thin shells. They depend on the geometry.
    """

    def __init__(self, shell, edge):
        P = self.patch = shell.patch
        self.k = k = "uv".index(edge[0])
        end = (P.U, P.V)[k][0 if edge[1] == "0" else -1]
        g = P.greville()[1 - k]
        uv = np.stack([np.full(len(g), end), g][::1 if k == 0 else -1], 1)
        self.R, self.shear = P.functions(uv), shell.theory == "shear"
        A, self.normal, self.J = self._surface()
        D = self.R[1 + k].tocoo()
        i = np.repeat(np.arange(len(g)), 3).reshape(-1, 3)[D.row]
        C = sp.csr_matrix((((D.data[:, None] * self.normal[D.row]).ravel()), (i.ravel(), (3 * D.col[:, None] + np.arange(3)).ravel())), shape=(len(g), shell.n))
        if self.shear:
            N = self.R[0].tocoo()
            C = C - sp.csr_matrix((N.data, (N.row, 3 * P.n + 2 * N.col + k)), shape=C.shape)
        self.scale = 1 / np.abs(C).max(axis=1).toarray().ravel()
        self.matrix = sp.csr_matrix(sp.diags(self.scale) @ C)

    def _surface(self):
        X = self.patch.P.reshape(-1, 3)
        A = [self.R[1] @ X, self.R[2] @ X]
        N = np.cross(*A)
        J = np.linalg.norm(N, axis=1)
        return A, N / J[:, None], J

    def gradient(self, m, d):
        """Derivative of ``m . matrix d`` with respect to the geometry, for ``matrix d = 0``.

        Parameters
        ----------
        m : numpy.ndarray
            Factors of the rows.
        d : numpy.ndarray
            Displacements of the shell.

        Returns
        -------
        tuple of numpy.ndarray
            Derivatives with respect to the control points, shape (nu nv, 3), and to the weights, shape (nu nv,).
        """
        R, k, n, X, w = self.R, 1 + self.k, self.normal, self.patch.P.reshape(-1, 3), self.patch.w.ravel()
        m, u = m * self.scale, d[:3 * len(w)].reshape(-1, 3)
        b = m[:, None] * (R[k] @ u)
        b = (b - n * np.sum(n * b, 1)[:, None]) / self.J[:, None]
        A = self._surface()[0]
        gA = [np.cross(A[1], b), np.cross(b, A[0])]
        gw = np.zeros(len(w))

        def weights(j, c, f):                                   # d(D_j f)/dw_i = (D_j R_i f_i - D_j (R_i f)) / w_i
            v = [R[q] @ f for q in (0, j)]
            nonlocal gw
            gw = gw + (np.sum((R[j].T @ c) * f, 1) - R[j].T @ np.sum(c * v[0], 1) - (R[0].T @ np.sum(c * v[1], 1) if j else 0)) / w
        for j in (1, 2):
            weights(j, gA[j - 1], X)
        weights(k, m[:, None] * n, u)
        if self.shear:
            weights(0, -m[:, None], d[3 * len(w):].reshape(-1, 2)[:, self.k][:, None])
        return R[1].T @ gA[0] + R[2].T @ gA[1], gw
