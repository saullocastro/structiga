"""Local refinement: patches with truncated hierarchical B-splines, whose elements are divided where it is wanted and nowhere else."""
import copy

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from . import _core
from .patch import EDGES, Patch

MOST = 2**25                                                    # elements of the finest level over the whole patch, for the tables of the levels


def _split(U):
    """Knots with every element halved."""
    x = np.unique(U)
    return np.sort(np.r_[U, (x[:-1] + x[1:]) / 2])


def _matrix(U, p, Uf):
    i, j, v = _core.refine(U, p, Uf, p)
    return sp.csr_matrix((v, (i, j)), shape=(len(Uf) - p - 1, len(U) - p - 1))


def _rows(A, B, i, j):
    """Rows (i, j) of the Kronecker product of two sparse matrices."""
    a, b = A[i], B[j]
    m, k = np.diff(a.indptr), np.diff(b.indptr)
    row = np.repeat(np.arange(len(i)), m)                       # every entry of the first with all of the second
    x = np.repeat(np.arange(a.nnz), k[row])
    start = np.cumsum(k[row]) - k[row]
    y = np.arange(len(x)) - np.repeat(start, k[row]) + np.repeat(b.indptr[:-1][row], k[row])
    return sp.csr_matrix((a.data[x] * b.data[y], a.indices[x] * B.shape[1] + b.indices[y], np.r_[0, np.cumsum(m * k)]), shape=(len(i), A.shape[1] * B.shape[1]))


def _count(mask):
    """Sums over all rectangles from the corner."""
    return np.cumsum(np.cumsum(np.pad(mask, ((1, 0), (1, 0))), 0, dtype=np.int64), 1)


def blossoms(U, p, e, x):
    """Factors of the p + 1 control values of polynomial pieces for their polar forms.

    Parameters
    ----------
    U : numpy.ndarray
        Knots.
    p : int
        Degree.
    e : numpy.ndarray
        Places k of the pieces between the knots k and k + 1, shape (m,).
    x : numpy.ndarray
        Arguments of the polar forms, shape (m, p).

    Returns
    -------
    numpy.ndarray
        Shape (m, p + 1), for the control values e - p to e.
    """
    K = U[e[:, None] + np.arange(-p, p + 1)]
    d = np.tile(np.eye(p + 1), (len(e), 1, 1))
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            a = ((x[:, r - 1] - K[:, j]) / (K[:, j + p - r + 1] - K[:, j]))[:, None]
            d[:, j] = (1 - a) * d[:, j - 1] + a * d[:, j]
    return d[:, p]


def _double(mask):
    return np.repeat(np.repeat(mask, 2, 0), 2, 1)


def _grown(mask, r):
    """All elements at most r elements away from those of the mask."""
    for k in (0, 1):
        n = mask.shape[k]
        c = np.cumsum(np.insert(mask, 0, False, k), k, dtype=np.int64)
        i = np.arange(n)
        mask = np.take(c, np.minimum(i + r + 1, n), k) > np.take(c, np.maximum(i - r, 0), k)
    return mask


class _Level:
    """Knots of one level, the elements between them and the supports of its B-splines."""

    def __init__(self, U, V, p, q):
        self.knots, self.degrees = (U, V), (p, q)
        self.at = [np.flatnonzero(np.diff(K) > 0) for K in (U, V)]      # places of the elements in the knots
        self.breaks = [np.unique(K) for K in (U, V)]
        self.cells = tuple(len(e) for e in self.at)
        self.shape = len(U) - p - 1, len(V) - q - 1
        i = [np.arange(n) for n in self.shape]
        self.lo = [np.searchsorted(e, k) for e, k in zip(self.at, i)]
        self.hi = [np.searchsorted(e, k + d, "right") for e, k, d in zip(self.at, i, (p, q))]

    def covered(self, mask):
        """How many elements of a mask lie in every support, and whether that is all of the support."""
        c, (a, b), (d, e) = _count(mask), self.lo, self.hi
        n = c[np.ix_(d, e)] - c[np.ix_(a, e)] - c[np.ix_(d, b)] + c[np.ix_(a, b)]
        return n, n == np.outer(d - a, e - b)


class LocalPatch(Patch):
    r"""Patch whose elements are divided in some places only, on truncated hierarchical B-splines.

    It is made by :meth:`structiga.Patch.split` or by the methods ``refined`` of the models. The surface is exactly that of the patch from which it was made.

    Parameters
    ----------
    coarse : Patch
        Patch with a tensor product mesh: the level 0.
    divided : list of numpy.ndarray
        For the levels 0, 1, ... which elements are divided into four, as masks over all elements of the level. The masks are extended, see Notes.
    void : array_like, optional
        Level and place (i, j) of elements without material in a trimmed shell, shape (m, 3).

    Attributes
    ----------
    coarse : Patch
        The patch of the level 0.
    divided : list of numpy.ndarray
        The masks after the extension.
    leaves : numpy.ndarray
        Level and place (i, j) in the level of every element, shape (n_elements, 3). The numbers of the elements are the rows.
    boxes : numpy.ndarray
        Ends (u0, v0, u1, v1) of the elements.
    U, V : numpy.ndarray
        Knots with all lines that bound an element anywhere: every element is a union of the rectangles between them.
    P, w : numpy.ndarray
        Control points and weights of the functions, shapes (n, 1, 3) and (n, 1): there are no rows and columns any more.

    See Also
    --------
    structiga.Patch.split : Divide elements given by their numbers.
    structiga.Shell.refined, structiga.Structure.refined : Divide elements near holes, joints, corners or points.

    Notes
    -----
    Let :math:`\Omega_l` be the union of the divided elements of the level :math:`l - 1`. The basis [1]_ has the B-splines of the level l whose support lies in :math:`\Omega_l`
    but not in :math:`\Omega_{l+1}`. A function of a coarse level is written with the B-splines of the next level, and those that lie in the finer region are taken out (truncation), level by level.
    The functions are not negative, linearly independent, and their sum is 1.

    A spline of the coarse patch has, for an active function of the level l, the same coefficient as in the full basis of this level [2]_. So the homogeneous control points :math:`(w P, w)`
    are rows of those of a uniform refinement: the surface does not change, and the weights stay positive.

    Two rules extend the masks. A divided element has at least all its neighbours divided: a single divided element would not contain any function of degree 3 of the finer level, and the
    refinement would have no effect. The support of a B-spline that touches a divided element of the level l lies in :math:`\Omega_l`: on every element only functions of
    two successive levels live, so the matrices stay sparse however deep the refinement goes [3]_.

    In a trimmed shell a third rule is needed. A coarse function could stay active because of an element in a hole that is not divided, although all of its support in the material is. On the material such functions are combinations of too few
    finer ones, and the stiffness matrix is singular. So elements without material are divided if a support reaches from them to a divided element. The basis is then the one that belongs to the material alone, and independent there.

    References
    ----------
    .. [1] C. Giannelli, B. Juettler and H. Speleers, "THB-splines: The truncated basis for hierarchical splines", *Computer Aided Geometric Design* 29 (2012) 485-498. doi:10.1016/j.cagd.2012.03.025
    .. [2] C. Giannelli, B. Juettler and H. Speleers, "Strongly stable bases for adaptively refined multilevel spline spaces", *Advances in Computational Mathematics* 40 (2014) 459-490. doi:10.1007/s10444-013-9315-2
    .. [3] A. Buffa and C. Giannelli, "Adaptive isogeometric methods with hierarchical splines: error estimator and convergence", *Mathematical Models and Methods in Applied Sciences* 26 (2016) 1-25. doi:10.1142/S0218202516500019

    Examples
    --------
    >>> import structiga as si
    >>> s = si.Patch([[[0, 0, 0], [0, 1, 0]], [[2, 0, 0], [2, 1, 0]]], 1).refine((3, 3), (8, 8))
    >>> t = s.split([0])
    >>> len(t.leaves), t.n, round(t.area(), 12)
    (76, 133, 2.0)
    """

    boxes = None                                                # an array here, computed once

    def __init__(self, coarse, divided, void=None):
        if isinstance(coarse, LocalPatch):
            raise ValueError("the level 0 must have a tensor product mesh")
        self.coarse, self.p, self.q = coarse, coarse.p, coarse.q
        self.void = np.zeros((0, 3), int) if void is None else np.unique(np.array(void, int).reshape(-1, 3), axis=0)
        self._mesh(divided)
        self._basis()
        self._free = False
        self._shape_from(coarse)

    # -- mesh
    def _mesh(self, divided):
        p, q = self.p, self.q
        L = _Level(self.coarse.U, self.coarse.V, p, q)
        r = max(1, (max(p, q) + 1) // 4)                        # so many neighbours on each side contain the support of a finer function
        marks = [np.array(m, bool) for m in divided]
        while marks and not marks[-1].any():
            marks.pop()
        n = L.cells
        for l, m in enumerate(marks):
            if m.shape != (n[0] << l, n[1] << l):
                raise ValueError(f"mask of the level {l} with the shape {m.shape}: the level has {n[0] << l} x {n[1] << l} elements")
        if n[0] * n[1] * 4.0**len(marks) > MOST:
            raise ValueError(f"{len(marks)} levels over {n[0]} x {n[1]} elements: the finest level would have more than {MOST} elements over the whole patch. Start from a finer mesh, or divide the patch")
        for l in range(len(marks) - 1, -1, -1):                 # from the finest level: what it needs of the coarser ones
            m = marks[l].copy()
            if l + 1 < len(marks):
                m |= _grown(marks[l + 1], max(p, q)).reshape(n[0] << l, 2, n[1] << l, 2).any((1, 3))
            empty = np.zeros(m.shape, bool)
            for a, i, j in self.void[self.void[:, 0] <= l]:
                empty[i << (l - a):(i + 1) << (l - a), j << (l - a):(j + 1) << (l - a)] = True
            while True:                                         # masks that are complete stay as they are, so that repeated refinement does not creep
                block = _grown(~_grown(~m, r), r)               # the elements in full squares of 2 r + 1 elements
                new = m | _grown(m & ~block & ~empty, r)
                new |= _grown(new & ~empty, max(p, q)) & empty
                if np.array_equal(new, m):
                    break
                m = new
            marks[l] = m
        self.divided, self.levels = marks, [L]
        for _ in marks:
            self.levels.append(_Level(*map(_split, self.levels[-1].knots), p, q))
        leaves, last = [], len(marks)
        for l in range(last + 1):
            here = np.ones(n, bool) if l == 0 else _double(marks[l - 1])
            i, j = np.nonzero(here & ~marks[l] if l < last else here)
            leaves.append(np.stack([np.full(len(i), l), i, j], 1))
        a = np.concatenate(leaves)
        a = a[np.argsort((a[:, 1] >> a[:, 0]) * n[1] + (a[:, 2] >> a[:, 0]), kind="stable")]        # those of one coarse element together, for the threads of the kernel
        self.leaves, up = a, last - a[:, 0]
        x, y = self.levels[-1].breaks
        self.boxes = np.stack([x[a[:, 1] << up], y[a[:, 2] << up], x[(a[:, 1] + 1) << up], y[(a[:, 2] + 1) << up]], 1)
        U = [np.sort(np.r_[K, np.setdiff1d(np.unique(b), K)]) for K, b in zip((self.coarse.U, self.coarse.V), (self.boxes[:, 0::2], self.boxes[:, 1::2]))]
        self.U, self.V = U

    # -- functions
    def _basis(self):
        p, q, levels = self.p, self.q, self.levels
        self._active, self._first, n, rep = [], [0], 0, None
        ids, mats, counts, plain, leaf, order = [], [], [], [], [], []
        for l, L in enumerate(levels):
            here = np.ones(L.cells, bool) if l == 0 else _double(self.divided[l - 1])
            touch, inside = L.covered(here)
            on = inside & ~L.covered(self.divided[l])[1] if l < len(levels) - 1 else inside
            i, j = np.nonzero(on)
            self._active.append(np.stack([i, j], 1))
            new = sp.csr_matrix((np.ones(len(i)), (i * L.shape[1] + j, n + np.arange(len(i)))), shape=(L.shape[0] * L.shape[1], n + len(i)))
            if l:                                               # the coarser functions in this level: truncated where a B-spline lies inside
                a, b = np.nonzero((touch > 0) & ~inside)
                M = _rows(_matrix(levels[l - 1].knots[0], p, L.knots[0]), _matrix(levels[l - 1].knots[1], q, L.knots[1]), a, b) @ rep
                M = sp.coo_matrix(M)
                new = new + sp.csr_matrix((M.data, ((a * L.shape[1] + b)[M.row], M.col)), shape=new.shape)
            rep, n = sp.csr_matrix(new), n + len(i)
            self._first.append(n)
            k = np.flatnonzero(self.leaves[:, 0] == l)          # the elements of this level
            if not len(k):
                continue
            a, b = (L.at[c][self.leaves[k, 1 + c]] - d for c, d in enumerate((p, q)))
            row = ((a[:, None, None] + np.arange(p + 1)[:, None]) * L.shape[1] + b[:, None, None] + np.arange(q + 1)).reshape(-1)
            m, nb = len(k), (p + 1) * (q + 1)
            C = rep[row].tocoo()
            keep = np.abs(C.data) > 1e-14
            cell, place, f, v = C.row[keep] // nb, C.row[keep] % nb, C.col[keep].astype(np.int64), C.data[keep]
            pair, at = np.unique(cell * np.int64(n) + f, return_inverse=True)
            count = np.bincount(pair // n, minlength=m)
            E = np.zeros((len(pair), nb))
            E[at.ravel(), place] = v
            same = (count == nb) & (np.bincount(cell[v == 1.0], minlength=m) == nb) & (np.bincount(cell, minlength=m) == nb)
            ids.append(pair % n), mats.append(E), counts.append(count), plain.append(same), order.append(k)
            leaf.append(np.stack([self.leaves[k, 0], self.leaves[k, 1], self.leaves[k, 2], a, b], 1))
        order, counts, plain, leaf = np.concatenate(order), np.concatenate(counts), np.concatenate(plain), np.concatenate(leaf)
        s = np.argsort(order)
        start = np.cumsum(counts) - counts                      # back to the order of the elements
        take = np.arange(counts.sum()) - np.repeat(np.cumsum(counts[s]) - counts[s], counts[s]) + np.repeat(start[s], counts[s])
        ids, mats = np.concatenate(ids)[take], np.concatenate(mats)[take]
        self._leaf = leaf[s].astype(np.int32), counts[s], ids.astype(np.int32), plain[s].astype(int), mats[~np.repeat(plain[s], counts[s])].ravel()
        self._mats = mats
        self.shape = n, 1
        self._of = np.concatenate([np.full(len(a), l) for l, a in enumerate(self._active)]), np.concatenate(self._active)        # level and place of every function

    def _shape_from(self, coarse):
        """Control points by the coefficients of the levels."""
        c, r = coarse, []
        for L, a in zip(self.levels, self._active):
            r.append(_rows(_matrix(c.U, c.p, L.knots[0]), _matrix(c.V, c.q, L.knots[1]), a[:, 0], a[:, 1]))
        T = sp.vstack(r).tocsr()
        w, dw = T @ c.w.ravel(), [T @ d.ravel() for d in c.dw]
        P = (T @ (c.w[..., None] * c.P).reshape(-1, 3)) / w[:, None]
        dP = [(T @ (c.w[..., None] * d + e[..., None] * c.P).reshape(-1, 3) - P * f[:, None]) / w[:, None] for d, e, f in zip(c.dP, c.dw, dw)]
        n, m = len(w), len(c.names)
        self.P, self.w, self.names = P.reshape(n, 1, 3), w.reshape(n, 1), c.names
        self.dP, self.dw = np.array(dP).reshape(m, n, 1, 3), np.array(dw).reshape(m, n, 1)
        self.base, self.T = c.base, sp.csr_matrix(T @ c.T)
        shift = np.broadcast_to(c._shift, (c.n, 3))
        self._shift = (T @ (c.w.reshape(-1, 1) * shift)) / w[:, None] if np.any(shift) else 0.0
        self._fix()

    def __repr__(self):
        return f"LocalPatch(degrees {self.p}, {self.q}; {len(self.leaves)} elements of {len(self.levels)} levels, {self.n} control points; {len(self.names)} parameters)"

    def _with(self, P, w=None, dP=None, dw=None, names=()):
        r = self._loose()
        n, m = self.n, len(names)
        r.P, r.w, r.names = np.array(P, float).reshape(n, 1, 3), self.w if w is None else np.array(w, float).reshape(n, 1), tuple(names)
        if not np.all(np.isfinite(r.P)) or not np.all(r.w > 0) or not np.all(np.isfinite(r.w)):
            raise ValueError("control points or weights that are not finite, or weights that are not positive")
        r.dP, r.dw = np.zeros((m, n, 1, 3)) if dP is None else np.array(dP, float).reshape(m, n, 1, 3), np.zeros((m, n, 1)) if dw is None else np.array(dw, float).reshape(m, n, 1)
        r.base, r.T, r._shift, r._free = r, sp.identity(n, format="csr"), 0.0, True        # _free: the geometry is not that of `coarse`
        r._fix()
        return r

    def _from(self, other):
        """Matrix from the homogeneous coefficients of a coarser mesh of the same patch to those of this one."""
        o = other if isinstance(other, LocalPatch) else LocalPatch(other, [])
        if (o.p, o.q) != (self.p, self.q) or any(len(a) != len(b) or not np.array_equal(a, b) for a, b in zip(o.levels[0].knots, self.levels[0].knots)):
            raise ValueError("the meshes do not have the same coarse mesh and degrees")
        (level, at), (leaf, count, ids, _, _) = self._of, self._leaf
        k = np.repeat(np.arange(len(count)), count)
        own = np.flatnonzero(leaf[k, 0] == level[ids])          # an element of its own level for every function
        k = k[own][np.unique(ids[own], return_index=True)[1]]
        e = o.element_at((self.boxes[k, :2] + self.boxes[k, 2:]) / 2)
        if np.any(np.abs(np.clip(self.boxes[k], np.tile(o.boxes[e, :2], 2), np.tile(o.boxes[e, 2:], 2)) - self.boxes[k]) > 0):
            raise ValueError("the mesh is not a refinement of the other one")
        F = [np.zeros((self.n, d + 1)) for d in (self.p, self.q)]
        for l in np.unique(o._leaf[0][e, 0]):
            for m in np.unique(level):
                i = np.flatnonzero((o._leaf[0][e, 0] == l) & (level == m))
                for c, d in enumerate((self.p, self.q)):
                    F[c][i] = blossoms(o.levels[l].knots[c], d, o._leaf[0][e[i], 3 + c] + d, self.levels[m].knots[c][at[i, c][:, None] + 1 + np.arange(d)])
        n, start = o._leaf[1], np.cumsum(o._leaf[1]) - o._leaf[1]
        row = np.repeat(np.arange(self.n), n[e])
        j = np.repeat(start[e] - np.r_[0, np.cumsum(n[e])[:-1]], n[e]) + np.arange(n[e].sum())
        v = np.einsum("ma,mb,mab->m", F[0][row], F[1][row], o._mats[j].reshape(-1, self.p + 1, self.q + 1))
        keep = np.abs(v) > 1e-14
        return sp.csr_matrix((v[keep], (row[keep], o._leaf[2][j][keep])), shape=(self.n, o.n))

    def _into(self, kernel, gu, gv, pts):
        if not len(pts):
            pts = self._gauss(self.p + 1, self.q + 1)
        leaf, count, ids, plain, E = self._leaf
        return kernel.add_local(self.p, self.q, [L.knots[0] for L in self.levels], [L.knots[1] for L in self.levels], np.unique(self.U), np.unique(self.V), leaf, count, ids, plain, E, self.w.ravel(), self.P.ravel(), gu, gv, pts)

    def _gauss(self, m, n, use=slice(None)):
        """Gauss points and weights of the elements: u, v, w."""
        (x, a), (y, b), B = np.polynomial.legendre.leggauss(m), np.polynomial.legendre.leggauss(n), self.boxes[use]
        h, k = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
        u, v = B[:, 0, None] + h[:, None] * (x + 1) / 2, B[:, 1, None] + k[:, None] * (y + 1) / 2
        return [np.repeat(u, n, 1).ravel(), np.tile(v, (1, m)).ravel(), ((h * k / 4)[:, None] * np.outer(a, b).ravel()).ravel()]

    def functions(self, uv):
        return [self._clean(R.copy()) for R in super().functions(uv)]        # they share their places
    functions.__doc__ = Patch.functions.__doc__

    @staticmethod
    def _clean(R):                                              # the kernel fills short rows up with zeros
        R.sum_duplicates()
        R.eliminate_zeros()
        return R

    @property
    def _plain(self):
        """The same functions without weights."""
        r = self._loose()
        r.w = np.ones_like(self.w)
        return r

    def element_at(self, uv):
        uv = self._places(uv)
        last = self.levels[-1]
        i, j = (np.clip(np.searchsorted(x, c, "right") - 1, 0, len(x) - 2) for x, c in zip(last.breaks, uv.T))
        if not hasattr(self, "_number"):                        # numbers of the elements by level
            self._number = [np.full(L.cells, -1, np.int32) for L in self.levels]
            for l, t in enumerate(self._number):
                k = np.flatnonzero(self.leaves[:, 0] == l)
                t[self.leaves[k, 1], self.leaves[k, 2]] = k
        r, m = np.full(len(uv), -1), len(self.levels) - 1
        for l, t in enumerate(self._number):
            f = t[i >> (m - l), j >> (m - l)]
            r = np.where(f >= 0, f, r)
        return r
    element_at.__doc__ = Patch.element_at.__doc__

    def centers(self):
        r = []
        for L, a in zip(self.levels, self._active):
            r.append(np.stack([np.stack([K[a[:, c] + 1 + s] for s in range(d)], 1).mean(1) for c, (K, d) in enumerate(zip(L.knots, L.degrees))], 1))
        return np.concatenate(r)
    centers.__doc__ = Patch.centers.__doc__

    def greville(self):
        """Refused: the control points have no rows and columns. :meth:`centers` gives one point for every function.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("a locally refined patch has no rows and columns of control points: use centers()")

    def edge(self, name, row=0):
        """Numbers of the control points along an edge, of all levels, in the direction of the increasing parameter.

        Parameters
        ----------
        name : str
            ``"u0"``, ``"u1"``, ``"v0"`` or ``"v1"``.
        row : int, optional
            0 for the functions that are not zero at the edge, 1 for those next to them. Both rows have the same places along the edge: at an edge at least two rows of elements are divided.

        Returns
        -------
        numpy.ndarray
            Numbers of the control points.

        Raises
        ------
        ValueError
            If the name is unknown, or the row is neither 0 nor 1.
        """
        if name not in EDGES:
            raise ValueError(f"unknown edge {name!r}, use one of {EDGES}")
        if row not in (0, 1):
            raise ValueError(f"row {row} of a locally refined patch: only 0 and 1 go along the whole edge")
        k, (level, at) = "uv".index(name[0]), self._of
        size = np.array([L.shape[k] for L in self.levels])[level]
        on = np.flatnonzero(at[:, k] == (row if name[1] == "0" else size - 1 - row))
        return on[np.lexsort((level[on], self.centers()[on, 1 - k]))]

    def _slopes(self, side):
        """Slope of the functions beside an edge across it, over that of the first level; side: numbers of control points."""
        return 2.0**self._of[0][side]

    def _edge_points(self, name):
        k, side = "uv".index(name[0]), self.edge(name)
        end = (self.U, self.V)[k][0 if name[1] == "0" else -1]
        d = (self.p, self.q)[1 - k]
        B = self.boxes[self.boxes[:, k if name[1] == "0" else k + 2] == end]
        K = np.unique(B[:, [1 - k, 3 - k]])                     # the elements at this edge
        base = (self.coarse.U, self.coarse.V)[1 - k]
        full = np.sort(np.r_[base, np.setdiff1d(K, base)])
        put = lambda g: np.insert(np.asarray(g, float)[:, None], k, end, 1)
        if len(full) - d - 1 == len(side):                      # all splines with these knots: their natural points
            return put([full[i + 1:i + d + 1].mean() for i in range(len(side))])
        x = (K[:-1, None] + np.diff(K)[:, None] * (np.arange(2 * d + 1) + .5) / (2 * d + 1)).ravel()     # fewer functions, as the finer region has gaps: points that tell them apart
        x = np.r_[K[0], x, K[-1]]
        R = self._plain.functions(put(x))[0][:, side].toarray()
        return put(np.sort(x[la.qr(R.T, pivoting=True, mode="economic")[2][:len(side)]]))

    def as_tensor(self):
        """The same surface with a tensor product mesh of all lines, for programs that know no local refinement.

        Returns
        -------
        Patch
            Patch with the knots `U`, `V`, without parameters.

        Notes
        -----
        The splines of this patch are splines of the finer mesh, so interpolation at its Greville points is exact.
        """
        from scipy.interpolate import BSpline
        g = [np.array([K[i + 1:i + d + 1].mean() for i in range(len(K) - d - 1)]) for K, d in ((self.U, self.p), (self.V, self.q))]
        uv = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 2)
        H = (self._plain.functions(uv)[0] @ np.hstack([self.w * self.P[:, 0], self.w])).reshape(len(g[0]), len(g[1]), 4)
        N = [BSpline.design_matrix(np.clip(x, K[0], K[-1]), K, d).toarray() for x, K, d in zip(g, (self.U, self.V), (self.p, self.q))]
        H = np.linalg.solve(N[0], H.reshape(len(g[0]), -1)).reshape(H.shape)
        H = np.moveaxis(np.linalg.solve(N[1], np.moveaxis(H, 1, 0).reshape(len(g[1]), -1)).reshape(len(g[1]), len(g[0]), 4), 1, 0)
        return Patch(H[..., :3] / H[..., 3:], (self.p, self.q), (self.U, self.V), H[..., 3])

    def to_structcad(self, model):
        """Make a structCAD sheet of this surface, see :meth:`as_tensor`.

        Parameters
        ----------
        model : structcad.Model
            Model that receives the face.

        Returns
        -------
        structcad.Shape
            Sheet of one face.
        """
        return self.as_tensor().to_structcad(model)

    def refine(self, degree=None, elements=(1, 1), knots=((), ())):
        """Refused: the degree and the uniform mesh belong to the patch before the local refinement. :meth:`structiga.Shell.refined` divides more elements.

        Parameters
        ----------
        degree : int or tuple of int, optional
            As in :meth:`structiga.Patch.refine`.
        elements : int or tuple of int, optional
            As in :meth:`structiga.Patch.refine`.
        knots : tuple of array_like, optional
            As in :meth:`structiga.Patch.refine`.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("a locally refined patch: raise the degree and refine uniformly before, or divide more elements with refined() of the shell")

    def _marks(self):
        return self.coarse, [m.copy() for m in self.divided]

    def _remade(self, marks, void=None):
        r = LocalPatch(self.coarse, marks, self.void if void is None else np.concatenate([self.void, void]))
        if not self._free:
            return r
        C, w = r._from(self), self.w.ravel()                    # moved after the refinement: the shape is carried over from this mesh
        v, dv = C @ w, [C @ d.ravel() for d in self.dw]
        P = (C @ (self.w * self.P[:, 0])) / v[:, None]
        dP = [(C @ (self.w * d[:, 0] + e * self.P[:, 0]) - P * f[:, None]) / v[:, None] for d, e, f in zip(self.dP, self.dw, dv)]
        t = r._with(P, v, np.array(dP), np.array(dv), self.names)
        if self.base is not self:
            t.base, t.T = r.base, r.T
        t._shift = (C @ (self.w * np.broadcast_to(self._shift, (self.n, 3)))) / v[:, None] if np.any(self._shift) else 0.0
        return t
