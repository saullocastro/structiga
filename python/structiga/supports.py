"""Linear constraints of the displacements: from rows C d = lambda c to d = Z q + lambda d0."""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.interpolate import BSpline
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
        self.edge, self.k = edge, "uv".index(edge[0])
        k = self.k
        g = uv = P._edge_points(edge)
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
        gw = _by_weights(self.patch, R, 1, gA[0], X) + _by_weights(self.patch, R, 2, gA[1], X) + _by_weights(self.patch, R, k, m[:, None] * n, u)
        if self.shear:
            gw = gw - _by_weights(self.patch, R, 0, m[:, None], d[3 * len(w):].reshape(-1, 2)[:, [self.k]])
        return R[1].T @ gA[0] + R[2].T @ gA[1], gw


WORDS = "normal", "across", "along"                             # directions of the shell itself


class Along:
    r"""Support of an edge along a direction that belongs to the surface.

    Parameters
    ----------
    shell : Shell
        The shell.
    edge : tuple
        Name of the edge and the direction: ``"normal"`` of the surface, ``"across"`` the edge in the surface, or ``"along"`` the edge. None in the place of the name stands for the whole surface, which must be flat, and its normal.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        Coefficients: one row per Greville point of the edge, or per control point of a flat surface.

    Raises
    ------
    ValueError
        If the whole surface is not flat.

    Notes
    -----
    The rows are :math:`q \cdot u = 0` with the unit vectors :math:`n = A_1 \times A_2 / |A_1 \times A_2|`, the tangent :math:`t` of the edge or :math:`n \times t` of the reference surface. The directions stay as they are when the shell moves, as those of all
    supports. A ring that is held along its normals can turn about its axis: at the Greville points this motion has no part along the normals.
    """

    def __init__(self, shell, edge):
        P, (name, self.word) = shell.patch, edge
        self.patch, self.edge = P, edge
        self.flat = name is None
        g = P.centers() if self.flat else P._edge_points(name)
        self.R, self.side = P.functions(g), None if self.flat else 1 - "uv".index(name[0])
        self.q = self._direction(*self._bases())
        if self.flat:
            if np.abs(self.q - self.q[0]).max() > 1e-7:
                raise ValueError("a curved face cannot be held along its normals: hold its edges so, or let it touch a rigid body with add_contact")
            self.q[:], self.N = self.q[0], sp.identity(P.n, format="csr")
        else:
            self.N = self.R[0]
        N = self.N.tocoo()
        C = sp.csr_matrix(((N.data[:, None] * self.q[N.row]).ravel(), (np.repeat(N.row, 3), (3 * N.col[:, None] + np.arange(3)).ravel())), shape=(N.shape[0], shell.n))
        C.data[np.abs(C.data) < 1e-15] = 0
        self.matrix = C

    def _bases(self):
        X = self.patch.P.reshape(-1, 3)
        return self.R[1] @ X, self.R[2] @ X

    def _direction(self, a, b):
        unit = lambda x: x / np.sqrt(np.sum(x * x, 1))[:, None]
        n = unit(np.cross(a, b))
        if self.word == "normal":
            return n
        t = unit((a, b)[self.side])
        return t if self.word == "along" else np.cross(n, t)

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
        P, A, u = self.patch, self._bases(), d[:3 * self.patch.n].reshape(-1, 3)
        c = m[:, None] * (self.N @ u)
        if self.flat:                                           # one normal, that at the first point
            c = np.vstack([c.sum(0), np.zeros((len(c) - 1, 3))])
        G = [np.zeros_like(c), np.zeros_like(c)]
        for j in (0, 1):
            for k in range(3):
                x = [a.astype(complex) for a in A]
                x[j][:, k] += 1e-30j * np.linalg.norm(A[j], axis=1).max()
                G[j][:, k] = np.sum(np.imag(self._direction(*x)) * c, 1) / 1e-30 / np.linalg.norm(A[j], axis=1).max()
        gw = 0.0 if self.flat else _by_weights(P, self.R, 0, m[:, None] * self.q, u)
        for j in (0, 1):
            gw = gw + _by_weights(P, self.R, 1 + j, G[j], P.P.reshape(-1, 3))
        return self.R[1].T @ G[0] + self.R[2].T @ G[1], gw


def _together(points, letters, n):
    """Rows that give control points, shape (m,), one displacement along the letters."""
    p = np.unique(points)
    k = ["xyz".index(c) for c in letters]
    a, b = (3 * p[1:, None] + k).ravel(), np.tile(3 * p[0] + np.array(k), len(p) - 1)
    i = np.arange(len(a))
    return sp.csr_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))], (np.r_[i, i], np.r_[a, b])), shape=(len(a), n))


class Pole:
    r"""Condition of the transverse shear strains at a side of a patch that is one point: the director has one direction there.

    Parameters
    ----------
    shell : Shell
        Shell with transverse shear.
    edge : str
        Name of the side.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        Coefficients, scaled to the largest entry 1 in every row.

    Raises
    ------
    ValueError
        If the surface has a tip there and no tangent plane.

    Notes
    -----
    Let :math:`a_1` lead away from the pole and :math:`a_2 = 0` along the side. The variables :math:`\gamma_\alpha = a_\alpha \cdot t` of a director that is a smooth function on the surface have on the side

    .. math::

        \gamma_1 = a_1 \cdot \tau, \qquad \gamma_2 = 0, \qquad \gamma_{2,1} = a_{1,2} \cdot \tau = \gamma_{1,2}

    with one tangent vector :math:`\tau`, two free numbers. Otherwise the energy grows with the logarithm of the size of the elements. The conditions are imposed at the Greville points of the side. The vector is eliminated:
    the values at two of the points give the others. They hold for displacements of any size, because a smooth deformation maps all :math:`a_1` by the same linear function.
    """

    def __init__(self, shell, edge):
        P = self.patch = shell.patch
        self.edge, self.k = edge, "uv".index(edge[0])
        k = self.k
        g = P._edge_points(edge)
        R = self.R = P.functions(g)
        A = R[1 + k] @ P.P.reshape(-1, 3)
        i = np.linalg.norm(A, axis=1).argmax()
        N = np.cross(A[i], A)
        j = np.linalg.norm(N, axis=1).argmax()
        N, size = N[j], np.linalg.norm(A[i])
        if not np.linalg.norm(N) > 1e-6 * size**2:
            raise ValueError(f"the surface has no tangent plane at the pole {edge!r}: all its lines leave in one direction")
        out = np.abs(A @ N).max() / np.linalg.norm(N) / size
        if out > 1e-6:
            raise ValueError(f"the pole {edge!r} is a tip, its tangents leave a plane by {np.degrees(np.arcsin(min(out, 1))):.3g} degrees: the director has no direction there")
        self.dual = np.cross(A[j], N) / (N @ N), np.cross(N, A[i]) / (N @ N)
        self.at, self.use = (i, j), np.setdiff1d(np.arange(len(g)), (i, j))
        self.f = np.stack([A[self.use] @ x for x in self.dual], 1)             # A of the others = f A of the two
        place = lambda M, c: sp.csr_matrix((M.tocoo().data, (M.tocoo().row, 3 * P.n + 2 * M.tocoo().col + c)), shape=(M.shape[0], shell.n))
        one = R[0][self.use] - sp.csr_matrix(self.f) @ R[0][[i, j]]
        side = P.edge(edge)
        zero = sp.csr_matrix((np.ones(len(side)), (np.arange(len(side)), side)), shape=(len(side), P.n))
        C = sp.vstack([place(one, k), place(zero, 1 - k), place(R[1 + k], 1 - k) - place(R[2 - k], k)]).tocsr()
        self.scale = 1 / np.abs(C).max(axis=1).toarray().ravel()
        self.matrix = sp.csr_matrix(sp.diags(self.scale) @ C)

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
        R, k, P, (i, j) = self.R, self.k, self.patch, self.at
        m, y = m * self.scale, d[3 * P.n:].reshape(-1, 2)
        a, b, v = m[:len(self.use)], m[-R[0].shape[0]:], R[0] @ y[:, k]
        c = np.zeros((len(v), 3))                               # factors of the changes of a_1
        c[self.use] = -a[:, None] * (v[i] * self.dual[0] + v[j] * self.dual[1])
        c[i], c[j] = -self.f[:, 0] @ c[self.use], -self.f[:, 1] @ c[self.use]
        e = np.zeros(len(v))
        e[self.use], e[i], e[j] = a, -self.f[:, 0] @ a, -self.f[:, 1] @ a
        g = _by_weights(P, R, 1 + k, c, P.P.reshape(-1, 3)) + _by_weights(P, R, 0, e[:, None], y[:, [k]])
        return R[1 + k].T @ c, g + _by_weights(P, R, 1 + k, b[:, None], y[:, [1 - k]]) - _by_weights(P, R, 2 - k, b[:, None], y[:, [k]])


def _by_weights(patch, R, j, c, f):
    """Derivative of sum(c * D_j f) with respect to the weights: d(D_j f)/dw_i = (D_j (R_i f_i) - D_j (R_i f)) / w_i."""
    v = [R[q] @ f for q in (0, j)]
    if j > 2:                                                   # second derivatives: the product has the mixed terms as well
        a, b = {3: (1, 1), 4: (2, 2), 5: (1, 2)}[j]
        return (np.sum((R[j].T @ c) * f, 1) - R[j].T @ np.sum(c * v[0], 1) - R[0].T @ np.sum(c * v[1], 1) - R[a].T @ np.sum(c * (R[b] @ f), 1) - R[b].T @ np.sum(c * (R[a] @ f), 1)) / patch.w.ravel()
    return (np.sum((R[j].T @ c) * f, 1) - R[j].T @ np.sum(c * v[0], 1) - (R[0].T @ np.sum(c * v[1], 1) if j else 0)) / patch.w.ravel()


def _polar(U, p, e, x):
    """Values of the polar forms of the p + 1 functions of the element [U[e], U[e + 1]] at the arguments x: the coefficient that continues their polynomials to a function with the inner knots x."""
    d = np.eye(p + 1)
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            k = e - p + j
            a = (x[r - 1] - U[k]) / (U[k + p - r + 1] - U[k])
            d[j] = (1 - a) * d[j - 1] + a * d[j]
    return d[p]


def _sources(P, uv, w, reach, share):
    """Functions that are cut off almost completely, and for each the control points and factors of the element whose polynomial takes its place."""
    n, spans, base = P.shape, [], []
    N, full = [], []
    for k, (U, p, b) in enumerate(((P.U, P.p, P.base.U), (P.V, P.q, P.base.V))):
        N.append(BSpline.design_matrix(uv[:, k], U, p).power(2).tocsr())
        x, a = np.polynomial.legendre.leggauss(p + 1)
        K = np.unique(U)
        x, a = ((K[:-1, None] + K[1:, None] + np.diff(K)[:, None] * x) / 2).ravel(), (np.diff(K)[:, None] * a / 2).ravel()
        full.append(BSpline.design_matrix(x, U, p).power(2).T @ a)
        e = np.flatnonzero(np.diff(U) > 0)                  # places of the elements in the knots
        spans.append(e)
        base.append(np.searchsorted(np.unique(b), U[e], "right") - 1)
    part = (N[0].T @ sp.diags(w) @ N[1]).toarray() / np.outer(*full)
    size = np.maximum(part, 0)**(1 / (2 * max(P.p, P.q) + 1))
    rows, use = [], []
    good = size >= share
    num = np.arange(P.n).reshape(n)
    small = np.argwhere(~good & reach.reshape(n))
    c = np.cumsum(np.cumsum(np.pad(~good, ((1, 0), (1, 0))), 0), 1)
    (a, b), p, q = spans, P.p, P.q
    bad = c[np.ix_(a + 1, b + 1)] - c[np.ix_(a - p, b + 1)] - c[np.ix_(a + 1, b - q)] + c[np.ix_(a - p, b - q)]
    source = np.argwhere(bad == 0)                          # elements without small functions
    if len(small) and len(source):
        far = np.zeros((len(small), len(source)))
        for k, (e, U, r) in enumerate(((a, P.U, p), (b, P.V, q))):
            i, B = small[:, k:k + 1], base[k]
            lo, hi = np.searchsorted(e, i), np.minimum(np.searchsorted(e, i + r, "right") - 1, len(e) - 1)      # the elements of the function
            t = source[:, k]
            far += np.maximum(np.maximum(lo - t, t - hi), 0)
            far[(B[t] < B[lo]) | (B[t] > B[hi])] = np.inf    # the surface is another polynomial there
        j = far.argmin(1)
        ok = far[np.arange(len(small)), j] <= 2
        line = [{}, {}]
        for (i1, i2), (e1, e2) in zip(small[ok], source[j[ok]]):
            f = []
            for k, (i, e, U, r) in enumerate(((i1, a[e1], P.U, p), (i2, b[e2], P.V, q))):
                if (i, e) not in line[k]:
                    line[k][i, e] = _polar(U, r, e, U[i + 1:i + r + 1])
                f.append(line[k][i, e])
            f = np.outer(*f)
            keep = np.abs(f) > 1e-14
            use.append(num[i1, i2]), rows.append((num[a[e1] - p:a[e1] + 1, b[e2] - q:b[e2] + 1][keep], f[keep]))
    return use, rows


def _sources_local(P, uv, w, reach, share):
    """The same in a locally refined patch. Active functions have the coefficients of the B-splines of their level, so the polar form gives them here as well."""
    N = lambda uv: P._plain.functions(uv)[0].power(2).T
    g = P._gauss(P.p + 1, P.q + 1)
    good = np.maximum(N(uv) @ w / (N(np.stack(g[:2], 1)) @ g[2]), 0)**(1 / (2 * max(P.p, P.q) + 1)) >= share
    (leaf, count, ids, _, _), (level, at) = P._leaf, P._of
    start = np.cumsum(count) - count
    small, source = np.flatnonzero(~good & reach), np.flatnonzero(np.add.reduceat(~good[ids], start) == 0)
    use, rows = [], []
    if not len(small) or not len(source):
        return use, rows
    far = np.zeros((len(small), len(source)))
    for k in (0, 1):
        lo, hi = (np.array([getattr(P.levels[l], x)[k][i] for l, i in zip(level[small], at[small, k])], float)[:, None] for x in ("lo", "hi"))
        scale = 2.0**(level[small][:, None] - leaf[source, 0])  # the elements in units of the level of the function
        a, b = leaf[source, 1 + k] * scale, (leaf[source, 1 + k] + 1) * scale
        far += np.where((b <= lo) | (a >= hi), np.ceil(np.maximum(lo - b, a - hi)) + 1, 0)
        K, x = np.unique((P.base.U, P.base.V)[k]), P.boxes[source][:, [k, 2 + k]].mean(1)
        ends = np.array([[P.levels[l].breaks[k][int(c)] for l, c in zip(level[small], e[:, 0])] for e in (lo, hi)])
        eps = 1e-9 * (K[-1] - K[0])
        first, last = np.searchsorted(K, ends[0] + eps, "right") - 1, np.searchsorted(K, ends[1] - eps, "right") - 1
        piece = np.searchsorted(K, x, "right") - 1
        far[(piece < first[:, None]) | (piece > last[:, None])] = np.inf
    j = far.argmin(1)
    for i, e, d in zip(small, source[j], far[np.arange(len(small)), j]):
        if d <= 2:
            f = [_polar(P.levels[leaf[e, 0]].knots[k], r, leaf[e, 3 + k] + r, P.levels[level[i]].knots[k][at[i, k] + 1:at[i, k] + r + 1]) for k, r in enumerate((P.p, P.q))]
            s = slice(start[e], start[e] + count[e])
            f = P._mats[s] @ np.outer(*f).ravel()
            keep = np.abs(f) > 1e-14
            use.append(i), rows.append((ids[s][keep], f[keep]))
    return use, rows


class Extension:
    r"""Extension of the inner functions of a trimmed patch to the functions that hardly reach the shell.

    Parameters
    ----------
    shell : Shell
        Shell on a trimmed patch.
    reached : numpy.ndarray of bool
        Unknowns with some stiffness, shape (n,).
    held : numpy.ndarray of bool
        Unknowns in given constraints, which are left as they are, shape (n,).
    share : float, optional
        Functions are extended if their share of the shell, as a length relative to the elements, is smaller. 0.02 by default.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        One row per extended unknown.
    functions : numpy.ndarray
        Numbers of the extended functions.

    Notes
    -----
    See :func:`condition`. The rows depend on the weights of the patch.
    """

    def __init__(self, shell, reached, held, share=0.02):
        P = self.patch = shell.patch
        reach = reached[:3 * P.n].reshape(-1, 3).any(1)
        use, rows = (_sources_local if hasattr(P, "leaves") else _sources)(P, *shell.points, reach, share)
        self.functions = np.array(use, int)
        E = sp.csr_matrix((np.concatenate([r[1] for r in rows]), np.concatenate([r[0] for r in rows]), np.cumsum([0] + [len(r[0]) for r in rows])), shape=(len(use), P.n)) if use else sp.csr_matrix((0, P.n))
        E = sp.csr_matrix((np.ones(len(use)), (np.arange(len(use)), self.functions)), shape=E.shape) - E
        m = 3 * P.n
        blocks = [(k, 3, 0) for k in range(3)] + [(k, 2, m) for k in range(2 * (shell.theory == "shear"))]
        self._parts, C = [], []
        for k, step, first in blocks:                           # the rows of one component: w_i d_i - sum e_ij w_j d_j = 0, divided by w_i
            at = first + step * np.arange(P.n) + k
            r = np.flatnonzero(~held[at[self.functions]])
            e, i = E[r], self.functions[r]
            self._parts.append((at, e, i))
            c = sp.coo_matrix(sp.diags(1 / P.w.ravel()[i]) @ e @ sp.diags(P.w.ravel()))
            C.append(sp.csr_matrix((c.data, (c.row, at[c.col])), shape=(len(r), shell.n)))
        self.matrix = sp.vstack(C).tocsr()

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
            Derivatives with respect to the control points, zero, and to the weights, shape (nu nv,).
        """
        g, k = np.zeros(self.patch.n), 0
        for at, e, i in self._parts:
            g += (e.T @ (m[k:k + len(i)] / self.patch.w.ravel()[i])) * d[at]
            k += len(i)
        return np.zeros((self.patch.n, 3)), g


def condition(K, Z):
    r"""Basis of the free displacements of a trimmed model that keeps the equations well conditioned.

    Parameters
    ----------
    K : scipy.sparse.spmatrix
        Linear stiffness, shape (n, n), positive semidefinite.
    Z : scipy.sparse.csr_matrix
        Basis of the free displacements from :func:`reduce`.

    Returns
    -------
    scipy.sparse.csr_matrix
        Scaled basis.

    See Also
    --------
    Extension

    Notes
    -----
    The outline of a trimmed patch leaves functions that reach the shell only in a corner of an element. Their stiffness is almost zero, and the condition number grows without limit as the corner shrinks [1]_.
    Two measures are taken.

    *Scaling.* Every function is divided by the square root of its diagonal term, which changes the equations but not the solution. Functions that do not reach the shell are taken out. This is enough for static
    solutions and frequencies.

    *Extension.* A linear buckling analysis needs more. The moment left in a sliver, times the second derivative of a displacement in the plane that costs almost no energy there, gives false modes whose load
    factors fall with the width of the sliver. Therefore functions whose share of the shell is very small get no unknowns of their own. In the way of the extended B-splines of [2]_, their coefficients are
    those that continue the polynomials of the nearest whole element, found by the polar form. They follow in homogeneous coordinates, so that rotations of any size stay exact. The share is
    :math:`(\int N^2 dA\,|_{shell} / \int N^2 dA)^{1 / (2p + 1)}`, about the length of the part inside relative to the elements, and the limit is 0.02. The continued polynomials have the
    order of accuracy of the others. When a design change takes a function over the limit, the results jump by some parts per million for p = 3.

    References
    ----------
    .. [1] F. de Prenter, C. V. Verhoosel, E. H. van Brummelen, M. G. Larson and S. Badia, "Stability and conditioning of immersed finite element methods: analysis and remedies", *Archives of
       Computational Methods in Engineering* 30 (2023) 3617-3656. doi:10.1007/s11831-023-09913-0
    .. [2] K. Höllig, U. Reif and J. Wipper, "Weighted extended B-spline approximation of Dirichlet problems", *SIAM Journal on Numerical Analysis* 39 (2001) 442-462.
       doi:10.1137/S0036142900373208
    """
    d = (Z.T @ K @ Z).diagonal()
    keep = np.flatnonzero(d > 0)
    return sp.csr_matrix(Z[:, keep] @ sp.diags(1 / np.sqrt(d[keep])))
