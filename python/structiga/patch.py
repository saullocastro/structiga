"""NURBS patches: geometry from arrays or from a structCAD face, refinement, and the chain rule to the design parameters."""
import weakref

import numpy as np
import scipy.sparse as sp

from . import _core
from ._fixed import Fixed

EDGES = ("u0", "u1", "v0", "v1")
_KERNELS = weakref.WeakKeyDictionary()                         # the kernel of a patch for single evaluations, with the arrays from which it was made


class _Par(np.ndarray):
    """Numbers of a load, with their derivatives with respect to design parameters. What is computed from them has none."""

    rates = {}


def _slopes_of(x, what):
    """Derivatives of the numbers x, some of which may be a Value: {name: array}."""
    r = {}
    for i, v in enumerate(x):
        if type(v).__name__ == "Expr":
            raise ValueError(f"{what}: an expression of structCAD is given as si.cad.value(model, expression), which hands on its derivatives")
        for n, s in getattr(v, "d", {}).items():
            r.setdefault(n, np.zeros(len(x)))[i] += s
    return r


def _filled(x, what="load"):
    """The three numbers that the kernel takes for a load, or more, with their derivatives."""
    rates = getattr(x, "rates", None)
    if rates is None:
        x = [x] if np.ndim(x) == 0 else x
        rates = {} if isinstance(x, np.ndarray) else _slopes_of(x, what)
    full = lambda y: np.r_[np.asarray(y, float).ravel(), 0, 0][:max(3, np.size(y))]
    v = full(x).view(_Par)
    v.rates = {n: full(r) for n, r in rates.items()}
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{what} {np.asarray(x, float)} is not finite")
    return v


def _plain(x, what, instead=""):
    """The argument itself, if it does not depend on design parameters: the gradients have no term for it, so its derivatives would be dropped without a word."""
    names = _named(x)
    if names:
        raise ValueError(f"{what} depends on {', '.join(map(repr, names))}, but the gradients do not contain this: give plain numbers, float(value)" + instead)
    return x


def _named(x):
    """Names of the parameters on which a number, or a list of them, depends."""
    if isinstance(x, (list, tuple)) or isinstance(x, np.ndarray) and x.dtype == object:
        return list(dict.fromkeys(n for y in x for n in _named(y)))
    return list(getattr(x, "d", None) or ()) if isinstance(x, float) else []


def _elsewhere(x, what):
    return f"{what}: a function of the place is not possible here; pressures, forces on a surface and forces along edges can be functions" if callable(x) else None


def _vector(x, what):
    """Three numbers with their derivatives, or a message that names the argument."""
    if callable(x):
        raise ValueError(_elsewhere(x, what))
    x = [x] if np.ndim(x) == 0 else x if isinstance(x, np.ndarray) and x.dtype != object else list(x)
    rates = {} if isinstance(x, np.ndarray) else _slopes_of(x, what)
    try:
        v = np.asarray(x, float)
    except (TypeError, ValueError):
        v = None
    if v is None or v.size != 3:
        raise ValueError(f"{what} {x[0] if v is not None and v.size == 1 else x!r}: three numbers (x, y, z) are needed")
    v = v.reshape(3).view(_Par)
    v.rates = rates
    return v


def _axis(x, what="direction"):
    """A direction: three numbers, or the letter of an axis."""
    return np.eye(3)["xyz".index(x)] if isinstance(x, str) and x in ("x", "y", "z") else np.array(_vector(_plain(x, what), what))


def _number(x, what):
    """One number, a Value with its derivatives, or a message that names the argument."""
    if callable(x):
        raise ValueError(_elsewhere(x, what))
    if np.ndim(x) or isinstance(x, str):
        raise ValueError(f"{what} {x!r}: one number is needed")
    _slopes_of([x], what)
    return x if getattr(x, "d", None) else float(x)


def _place(x, columns=None):
    """Places as rows of two parameters (u, v) or of three coordinates (x, y, z)."""
    try:
        a = np.atleast_2d(np.asarray(x, float))
    except (TypeError, ValueError):
        a = np.zeros((0, 0))
    if a.ndim != 2 or a.shape[1] not in ((2, 3) if columns is None else (columns,)) or not len(a):
        raise ValueError(f"place {x!r}: " + ("points (x, y, z) in space are needed" if columns == 3 else "parameters (u, v) or a point (x, y, z) in space are needed"))
    return a


def _pair(what, x):
    """Whole numbers for u and v; one stands for both."""
    x = (x, x) if np.ndim(x) == 0 else tuple(x)
    if len(x) != 2 or any(isinstance(k, str) or int(k) != k for k in x):
        raise ValueError(f"{what} {x!r}: a whole number is needed, or one for u and one for v")
    return int(x[0]), int(x[1])


def _open(name, p, n):
    """Clamped knots with equal divisions from 0 to 1."""
    if n < p + 1:
        raise ValueError(f"{n} control points along {name}: degree {p} needs at least {p + 1}")
    return np.r_[np.zeros(p), np.linspace(0.0, 1.0, n - p + 1), np.ones(p)]


def _knots(name, U, p, n):
    U = np.asarray(U, float)
    if not (1 <= p <= 15):
        raise ValueError(f"degree {p} in {name}: it must be from 1 to 15")
    if U.ndim != 1 or len(U) != n + p + 1:
        raise ValueError(f"{len(U)} knots in {name}, but degree {p} and {n} control points need {n + p + 1}")
    if not np.all(np.isfinite(U)) or np.any(np.diff(U) < 0):
        raise ValueError(f"the knots in {name} must be finite and must not decrease")
    if U[p] != U[0] or U[-p - 1] != U[-1] or not U[0] < U[-1]:
        raise ValueError(f"the knots in {name} must be clamped: the first and the last {p + 1} equal, got {U[:p + 1]} and {U[-p - 1:]}")
    x, m = np.unique(U[p + 1:n], return_counts=True)
    if len(m) and m.max() > p:
        raise ValueError(f"the surface is torn at {name} = {x[m.argmax()]}: knot of multiplicity {m.max()} with degree {p}")
    return U


class Patch(Fixed):
    r"""Untrimmed NURBS surface, with derivatives of its control points with respect to design parameters.

    Parameters
    ----------
    control : array_like
        Control points, shape (nu, nv, 3) (length). The first index runs along u.
    degree : int or (int, int)
        Degrees along u and v, 1 to 15. The shell element needs at least 2 (:meth:`refine`).
    knots : (array_like, array_like), optional
        Clamped knots along u and v, ``nu + p + 1`` and ``nv + q + 1`` values. By default, or for None in the place of one of them, equal divisions from 0 to 1.
    weights : array_like, optional
        Positive weights, shape (nu, nv). All 1 by default.
    dP, dw : array_like, optional
        Derivatives of the control points and the weights with respect to the design parameters, shapes (n_params, nu, nv, 3) and (n_params, nu, nv).
        No parameters by default.
    names : sequence of str, optional
        Names of the parameters.

    Attributes
    ----------
    P, w : numpy.ndarray
        Control points, shape (nu, nv, 3), and weights, shape (nu, nv).
    p, q : int
        Degrees along u and v.
    U, V : numpy.ndarray
        Knots along u and v.
    T : scipy.sparse.csr_matrix
        Refinement matrix from the control points of `base` to those of this patch, in homogeneous coordinates.
    base : Patch
        The patch from which this one was refined; the patch itself if it was not refined.

    Raises
    ------
    ValueError
        If the arrays do not fit together, a weight is not positive, or a knot has a multiplicity that tears the surface.

    See Also
    --------
    Shell : Shell model on a patch.

    Notes
    -----
    The surface is [1]_

    .. math::

        X(u, v) = \sum_i R_i(u, v)\, P_i, \qquad R_i = \frac{N_i w_i}{\sum_j N_j w_j},

    with :math:`N_i` the products of the B-splines of both directions. The control point with the indices (i, j) has the number
    ``i * nv + j``.

    References
    ----------
    .. [1] L. Piegl and W. Tiller, *The NURBS Book*, 2nd ed., Springer, 1997. doi:10.1007/978-3-642-59223-2

    Examples
    --------
    >>> import structiga as si
    >>> s = si.Patch([[[0, 0, 0], [0, 1, 0]], [[2, 0, 0], [2, 1, 0]]], 1)
    >>> s = s.refine(degree=(3, 3), elements=(4, 2))
    >>> s.shape, round(s.area(), 12)
    ((7, 5), 2.0)
    """

    _FIXED = dict.fromkeys(("P", "w", "U", "V", "p", "q"), "Make a new Patch(control, degree, knots, weights).")

    def __init__(self, control, degree, knots=(None, None), weights=None, *, dP=None, dw=None, names=()):
        self.P = np.array(control, float)
        if self.P.ndim != 3 or self.P.shape[2] != 3:
            raise ValueError(f"control points of shape {self.P.shape}: (nu, nv, 3) is needed")
        nu, nv = self.shape = self.P.shape[:2]
        self.p, self.q = _pair("degree", degree)
        if knots is None or len(knots) != 2:
            raise ValueError("knots: two lists are needed, along u and along v, or None in the place of one")
        self.U, self.V = (_knots(d, _open(d, k, n) if x is None else x, k, n) for d, x, k, n in zip("uv", knots, (self.p, self.q), (nu, nv)))
        self.w = np.ones((nu, nv)) if weights is None else np.array(weights, float)
        if self.w.shape == (nu * nv,):                          # in the order of the control points
            self.w = self.w.reshape(nu, nv)
        if self.w.shape != (nu, nv):
            raise ValueError(f"weights of shape {self.w.shape}: {(nu, nv)} is needed, one for each control point")
        if not np.all(np.isfinite(self.P)):
            raise ValueError("control points that are not finite")
        if not np.all(self.w > 0) or not np.all(np.isfinite(self.w)):
            raise ValueError(f"weights must be positive and finite, the smallest is {self.w.min()}")
        self.names = tuple(names)
        n = len(self.names) if dP is None else len(dP)
        self.dP = np.zeros((n, nu, nv, 3)) if dP is None else np.array(dP, float).reshape(n, nu, nv, 3)
        self.dw = np.zeros((n, nu, nv)) if dw is None else np.array(dw, float).reshape(n, nu, nv)
        if not self.names:
            self.names = tuple(f"p{i}" for i in range(n))
        if len(self.names) != n:
            raise ValueError(f"{len(self.names)} names for {n} parameters")
        self.base, self.T, self._shift = self, sp.identity(nu * nv, format="csr"), 0.0      # _shift: imperfection added after the refinement
        self._fix()

    def __repr__(self):
        return f"Patch(degrees {self.p}, {self.q}; {self.shape[0]} x {self.shape[1]} control points; {len(self.names)} parameters)"

    @property
    def n(self):
        """Number of control points.

        Returns
        -------
        int
            ``nu * nv``.
        """
        return self.w.size

    # -- geometry
    def _kernel(self):
        now = self.U, self.V, self.P, self.w
        old = _KERNELS.get(self)
        if old is not None and all(np.array_equal(a, b) for a, b in zip(now, old[1])):
            return old[0]
        k = _core.Model()
        self._into(k, _core.gauss(self.U, self.p, self.p + 1), _core.gauss(self.V, self.q, self.q + 1), [])
        _KERNELS[self] = k, [np.array(a) for a in now]
        return k

    def _into(self, kernel, gu, gv, pts):
        """Add the patch to a model of the kernel, with rules along u and v, and points of the surface if it is not whole."""
        return kernel.add(self.p, self.q, self.U, self.V, self.w.ravel(), self.P.ravel(), gu, gv, pts)

    def _with(self, P, w=None, dP=None, dw=None, names=()):
        """The same mesh with another geometry."""
        return Patch(np.reshape(P, self.P.shape), (self.p, self.q), (self.U, self.V), self.w if w is None else w, dP=dP, dw=dw, names=names)

    # -- elements
    @property
    def boxes(self):
        """Ends of the elements in the parameters.

        Returns
        -------
        numpy.ndarray
            (u0, v0, u1, v1) of every element, shape (n_elements, 4). The element (i, j) has the number ``i * n_v + j``.
        """
        x, y = np.unique(self.U), np.unique(self.V)
        i, j = (k.ravel() for k in np.indices((len(x) - 1, len(y) - 1)))
        return np.stack([x[i], y[j], x[i + 1], y[j + 1]], 1)

    def element_at(self, uv):
        """Numbers of the elements in which points lie.

        Parameters
        ----------
        uv : array_like
            Parameters of the points, shape (m, 2). A point on a line belongs to the element above it.

        Returns
        -------
        numpy.ndarray
            Numbers as in `boxes`.
        """
        i, j = (np.clip(np.searchsorted(np.unique(U), x, "right") - 1, 0, len(np.unique(U)) - 2) for U, x in zip((self.U, self.V), self._places(uv).T))
        return i * (len(np.unique(self.V)) - 1) + j

    def centers(self):
        """One natural point for every control point: the means of the inner knots of its function (Greville).

        Returns
        -------
        numpy.ndarray
            Parameters (u, v), shape (n, 2).
        """
        return np.stack(np.meshgrid(*self.greville(), indexing="ij"), -1).reshape(-1, 2)

    def _slopes(self, side):
        return 1.0

    def _edge_points(self, name):
        """As many points on an edge as it has control points, at which its functions are independent."""
        k = "uv".index(name[0])
        return np.insert(self.greville()[1 - k][:, None], k, (self.U, self.V)[k][0 if name[1] == "0" else -1], 1)

    def _marks(self):
        return self, []

    def _remade(self, marks, void=None):
        from .hierarchy import LocalPatch
        return LocalPatch(self, marks, void)

    def split(self, elements):
        r"""Divide elements into four without changing the surface, and the others only where the functions need it.

        Parameters
        ----------
        elements : array_like of int
            Numbers of the elements, rows of `boxes`, or a mask over all elements.

        Returns
        -------
        structiga.hierarchy.LocalPatch
            Patch with truncated hierarchical B-splines, with the derivatives of its control points, `T` and `base`. It can be divided again.

        Raises
        ------
        ValueError
            If a number does not exist, or the levels would become too many.

        See Also
        --------
        refine : Uniform refinement.
        structiga.Shell.refined : Refinement near places of a model, with its supports and loads.

        Notes
        -----
        See :class:`structiga.hierarchy.LocalPatch`. The neighbours of the elements are divided as well: a single finer element would not contain any new function.
        """
        n, e = len(self.boxes), np.asarray(elements)
        if e.dtype == bool and e.shape == (n,):
            e = np.flatnonzero(e)
        e = np.unique(e.astype(int).ravel())
        if len(e) and (e[0] < 0 or e[-1] >= n):
            raise ValueError(f"elements {e[0]} to {e[-1]}: the patch has 0 to {n - 1}")
        coarse, marks = self._marks()
        at = np.stack([np.zeros(n, int), *np.indices([len(np.unique(U)) - 1 for U in (self.U, self.V)]).reshape(2, -1)], 1) if coarse is self else self.leaves
        cells = [len(np.unique(U)) - 1 for U in (coarse.U, coarse.V)]
        while len(e) and len(marks) <= at[e, 0].max():
            marks.append(np.zeros((cells[0] << len(marks), cells[1] << len(marks)), bool))
        for l in range(len(marks)):
            k = e[at[e, 0] == l]
            marks[l][at[k, 1], at[k, 2]] = True
        return self._remade(marks)

    def _places(self, uv):
        """Points as an array, refused if one is outside the patch."""
        uv = np.atleast_2d(np.asarray(uv, float))
        lo, hi = np.array([self.U[0], self.V[0]]), np.array([self.U[-1], self.V[-1]])
        tiny = 1e-13 * (hi - lo)                                # corners that a CAD kernel gives with their rounding
        uv = np.where((uv < lo) & (uv >= lo - tiny), lo, np.where((uv > hi) & (uv <= hi + tiny), hi, uv))
        bad = np.any(~((uv >= lo) & (uv <= hi)), axis=1)
        if bad.any():
            raise ValueError(f"point (u, v) = {tuple(uv[bad.argmax()].tolist())} outside the patch, which goes from {tuple(np.asarray(lo).tolist())} to {tuple(np.asarray(hi).tolist())}")
        return uv

    def functions(self, uv):
        """Rational functions and their derivatives at points.

        Parameters
        ----------
        uv : array_like
            Parameters of the points, shape (m, 2).

        Returns
        -------
        list of scipy.sparse.csr_matrix
            Six matrices of shape (m, n): the values and the derivatives with respect to u, v, uu, vv and uv.

        Raises
        ------
        ValueError
            If a point is outside the patch.
        """
        uv = self._places(uv)
        ids, R = self._kernel().functions(0, uv)
        ptr = np.arange(0, ids.size + 1, ids.shape[1])
        return [sp.csr_matrix((R[:, k].ravel(), ids.ravel(), ptr), shape=(len(uv), self.n)) for k in range(6)]

    def evaluate(self, uv, field=None):
        """Points of the surface, or values of a field given at the control points.

        Parameters
        ----------
        uv : array_like
            Parameters of the points, shape (m, 2).
        field : array_like, optional
            Values at the control points, shape (n,) or (n, k). By default the control points themselves.

        Returns
        -------
        numpy.ndarray
            Shape (m, 3), (m,) or (m, k).
        """
        return self._net_at(uv, self.P.reshape(-1, 3) if field is None else np.asarray(field, float), 1)[0]

    def _closest(self, X):
        """Parameters of the closest points of the surface, and the distances."""
        from .joints import _Surface
        known = self.__dict__.get("_surface")
        if known is None or known.patch is not self:            # a copy with other control points has the surface of the first
            known = self.__dict__["_surface"] = _Surface(self)
        return known.project(X)

    def _net_at(self, uv, B, orders=6):
        """The products of `functions` with values at the control points (n, k) or (n,), without sparse matrices: shape (orders, m, k) or (orders, m)."""
        ids, R = self._kernel().functions(0, self._places(uv))
        B = B[ids]
        return (R[:, :orders] @ B).transpose(1, 0, 2) if B.ndim == 3 else (R[:, :orders] @ B[..., None])[..., 0].T

    def _spread(self, uv, q):
        """The transposed products: values q (m, orders, k) at points, summed at the control points, shape (n, k)."""
        ids, R = self._kernel().functions(0, self._places(uv))
        T = np.swapaxes(R[:, :q.shape[1]], 1, 2) @ q
        return np.stack([np.bincount(ids.ravel(), T[..., k].ravel(), self.n) for k in range(q.shape[2])], 1)

    def area(self):
        """Area of the surface by the quadrature of the elements.

        Returns
        -------
        float
            Area (length squared), with ``p + 1`` by ``q + 1`` Gauss points in each element.
        """
        return float(np.sum(self._kernel().load([(0, "surface", "surface", [1.0, 0.0, 0.0], 0.0, 0.0)], [])))

    def greville(self):
        """Greville abscissae, the means of ``p`` consecutive knots: one natural point per control point.

        Returns
        -------
        tuple of numpy.ndarray
            Parameters u of the rows and v of the columns of control points.
        """
        return (np.array([self.U[i + 1:i + self.p + 1].mean() for i in range(self.shape[0])]),
                np.array([self.V[i + 1:i + self.q + 1].mean() for i in range(self.shape[1])]))

    def edge(self, name, row=0):
        """Numbers of the control points along an edge.

        Parameters
        ----------
        name : str
            ``"u0"`` (first u), ``"u1"`` (last u), ``"v0"`` or ``"v1"``.
        row : int, optional
            0 for the edge itself, 1 for the row next to it, and so on.

        Returns
        -------
        numpy.ndarray
            Numbers of the control points in the direction of the increasing parameter.

        Raises
        ------
        ValueError
            If the name is unknown.
        """
        if name not in EDGES:
            raise ValueError(f"unknown edge {name!r}, use one of {EDGES}")
        g = np.arange(self.n).reshape(self.shape)
        g = g if name[0] == "u" else g.T
        return g[row if name[1] == "0" else len(g) - 1 - row].copy()

    # -- refinement
    def refine(self, degree=None, elements=1, knots=((), ())):
        r"""Raise the degrees and insert knots without changing the surface.

        Parameters
        ----------
        degree : int or (int, int), optional
            New degrees along u and v, not smaller than the present ones. Unchanged by default.
        elements : int or (int, int), optional
            Number of equal parts into which every element is divided along u and v. 1 by default.
        knots : tuple of array_like, optional
            Further knots to insert along u and v; a value given twice is inserted twice.

        Returns
        -------
        Patch
            The refined patch, with the derivatives of its control points, `T` and `base`.

        Raises
        ------
        ValueError
            If a degree would become smaller, or a knot is not inside the patch.

        See Also
        --------
        pull_back : Gradients with respect to the control points before the refinement.

        Notes
        -----
        The degree is raised first, which repeats every knot and so keeps the continuity of the surface; the inserted knots then have the full
        continuity of the new degree. The refined functions contain the coarse ones, :math:`N^c = N^f T`, and the homogeneous control
        points :math:`(w P, w)` follow by :math:`T`. The entries of :math:`T` are values of polar forms of the coarse functions [1]_, computed for each
        direction; :math:`T` is the Kronecker product of the two.

        References
        ----------
        .. [1] L. Ramshaw, "Blossoms are polar forms", *Computer Aided Geometric Design* 6 (1989) 323-358. doi:10.1016/0167-8396(89)90032-0
        """
        degree, elements = (self.p, self.q) if degree is None else _pair("degree", degree), _pair("elements", elements)
        Ts, new = [], []
        for name, U, p, r, m, extra in zip("uv", (self.U, self.V), (self.p, self.q), degree, elements, knots):
            if r < p:
                raise ValueError(f"degree {r} in {name} is below the present degree {p}")
            if m < 1:
                raise ValueError(f"{m} elements in {name}: at least 1 is needed")
            x, mult = np.unique(U, return_counts=True)
            extra = np.asarray(extra, float)
            if np.any((extra <= x[0]) | (extra >= x[-1])):
                raise ValueError(f"knots {extra} in {name} must be inside ({x[0]}, {x[-1]})")
            cut = (x[:-1, None] + np.diff(x)[:, None] * np.arange(1, m) / m).ravel()
            Uf = np.sort(np.r_[np.repeat(x, mult + r - p), cut, extra])
            i, j, v = _core.refine(U, p, Uf, r)
            Ts.append(sp.csr_matrix((v, (i, j)), shape=(len(Uf) - r - 1, len(U) - p - 1)))
            new.append(Uf)
        T = sp.csr_matrix(sp.kron(*Ts))
        shape = tuple(t.shape[0] for t in Ts)
        w, dw = T @ self.w.ravel(), [T @ d.ravel() for d in self.dw]
        P = (T @ (self.w[..., None] * self.P).reshape(-1, 3)) / w[:, None]
        dP = [(T @ (self.w[..., None] * d + e[..., None] * self.P).reshape(-1, 3) - P * f[:, None]) / w[:, None] for d, e, f in zip(self.dP, self.dw, dw)]
        r = Patch(P.reshape(shape + (3,)), degree, new, w, dP=np.array(dP).reshape((-1,) + shape + (3,)), dw=np.array(dw).reshape((-1,) + shape), names=self.names)
        r.base, r.T = self.base, sp.csr_matrix(T @ self.T)
        return r

    def pull_back(self, gP, gw=None):
        r"""Turn a gradient for the control points of this patch into one for the patch before the refinement.

        Parameters
        ----------
        gP : array_like
            Derivatives of a quantity with respect to the control points of this patch, shape (nu, nv, 3).
        gw : array_like, optional
            Derivatives with respect to the weights, shape (nu, nv). Zero by default.

        Returns
        -------
        tuple of numpy.ndarray
            Gradients with respect to ``base.P`` and ``base.w``.

        Notes
        -----
        This is the transpose of the derivative of :math:`P^f = T(w P) / T w`, so nothing is differentiated numerically.
        """
        b, w, P = self.base, self.w.ravel(), self.P.reshape(-1, 3) - self._shift
        g = np.asarray(gP, float).reshape(-1, 3) / w[:, None]
        h = self.T.T @ g
        gw = 0 if gw is None else np.asarray(gw, float).ravel()
        dw = np.sum(h * b.P.reshape(-1, 3), 1) + self.T.T @ (gw - np.sum(g * P, 1))
        return (b.w.ravel()[:, None] * h).reshape(b.P.shape), dw.reshape(b.w.shape)

    def chain(self, gP, gw=None):
        """Derivatives with respect to the design parameters from those with respect to the control points.

        Parameters
        ----------
        gP : array_like
            Gradient with respect to the control points, shape (nu, nv, 3).
        gw : array_like, optional
            Gradient with respect to the weights, shape (nu, nv). Zero by default.

        Returns
        -------
        numpy.ndarray
            One value per parameter, in the order of `names`.
        """
        r = np.tensordot(self.dP, np.asarray(gP, float).reshape(self.P.shape), 3)
        return r if gw is None else r + np.tensordot(self.dw, np.asarray(gw, float).reshape(self.w.shape), 2)

    def moved(self, P, w=None):
        """Patch with the same knots and other control points.

        Parameters
        ----------
        P : array_like
            Control points, shape (nu, nv, 3).
        w : array_like, optional
            Weights. Unchanged by default.

        Returns
        -------
        Patch
            New patch without parameters.
        """
        return self._with(P, w)

    # -- structCAD
    def to_structcad(self, model):
        """Make a structCAD sheet of this surface.

        Parameters
        ----------
        model : structcad.Model
            Model that receives the face.

        Returns
        -------
        structcad.Shape
            Sheet of one face with the same control points, weights and knots.
        """
        return model.nurbs_face(self.P.tolist(), (self.p, self.q), knots=(self.U.tolist(), self.V.tolist()), weights=self.w.tolist())

    @classmethod
    def from_spline(cls, spline):
        """Patch of the whole spline surface below a face of structCAD, with its derivatives.

        Parameters
        ----------
        spline : structcad.splines.SplineFace
            What ``face.spline()`` returns. A trimmed face needs the quadrature of its part in addition, see ``Structure.from_shape``.

        Returns
        -------
        Patch
            Patch with the same knots; `dP` and `dw` belong to the parameters of the model.
        """
        s = spline
        return cls(s.points, s.degrees, s.knots, s.weights, dP=np.moveaxis(s.d_points, 3, 0), dw=np.moveaxis(s.d_weights, 2, 0), names=s.names)

    @classmethod
    def from_face(cls, face, shape=None):
        r"""Read a whole face of structCAD, with the exact derivatives of its control points.

        Parameters
        ----------
        face : structcad.api.Face
            Face that covers its whole patch: bounded by four edges, without holes. Planes, cylinders, cones, spheres and tori between lines and circular
            arcs, and spline faces.
        shape : structcad.Shape, optional
            Not needed any more: structCAD knows the derivatives of the control points of all its faces.

        Returns
        -------
        Patch
            Rational patch of the lowest degrees that represent the face; `dP` and `dw` belong to the parameters of the model.

        Raises
        ------
        ValueError
            If the face is trimmed, has holes or poles, or becomes trimmed when a parameter changes.

        See Also
        --------
        refine : Needed before the analysis, because a plane has the degrees 1, 1.
        structiga.Structure.from_shape : Shells from all faces of a shape, trimmed or not.

        Notes
        -----
        The patch is that of ``face.spline()``, see :class:`structcad.splines.SplineFace` for its form.
        """
        s = face.spline()
        n, holes = len(s.outline), max((c.loop for c in s.outline), default=0)
        what = f"the {s.kind} face {face.index}"
        if holes:
            raise ValueError(f"{what} has {holes} holes: only whole patches can be read alone. Structure.from_shape takes trimmed faces")
        if s.poles or n < 4:
            raise ValueError(f"{what} has {n} edges: a patch needs four. Split the face, and keep poles out of it, or use Structure.from_shape")
        if s.leaving:
            raise ValueError(f"{what} is a whole patch only at the present values of the parameters {s.leaving}: its gradients need Structure.from_shape")
        if not s.whole:
            raise ValueError(f"{what} is trimmed: its area is {face.area:.9g}, a part of its patch. Structure.from_shape takes trimmed faces")
        return cls.from_spline(s)
