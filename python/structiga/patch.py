"""NURBS patches: geometry from arrays or from a structCAD face, refinement, and the chain rule to the design parameters."""
import numpy as np
import scipy.sparse as sp

from . import _core

EDGES = ("u0", "u1", "v0", "v1")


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


class Patch:
    r"""Untrimmed NURBS surface, with derivatives of its control points with respect to design parameters.

    Parameters
    ----------
    p, q : int
        Degrees along u and v, 1 to 15. The shell element needs at least 2 (:meth:`refine`).
    U, V : array_like
        Clamped knots, ``nu + p + 1`` and ``nv + q + 1`` values.
    P : array_like
        Control points, shape (nu, nv, 3) (length).
    w : array_like, optional
        Positive weights, shape (nu, nv). All 1 by default.
    dP, dw : array_like, optional
        Derivatives of `P` and `w` with respect to the design parameters, shapes (n_params, nu, nv, 3) and (n_params, nu, nv).
        No parameters by default.
    names : sequence of str, optional
        Names of the parameters.

    Attributes
    ----------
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
    >>> s = si.Patch(1, 1, [0, 0, 1, 1], [0, 0, 1, 1], [[[0, 0, 0], [0, 1, 0]], [[2, 0, 0], [2, 1, 0]]])
    >>> s = s.refine(degree=(3, 3), elements=(4, 2))
    >>> s.shape, round(s.area(), 12)
    ((7, 5), 2.0)
    """

    def __init__(self, p, q, U, V, P, w=None, dP=None, dw=None, names=()):
        self.P = np.array(P, float)
        if self.P.ndim != 3 or self.P.shape[2] != 3:
            raise ValueError(f"control points of shape {self.P.shape}: (nu, nv, 3) is needed")
        nu, nv = self.shape = self.P.shape[:2]
        self.p, self.q = int(p), int(q)
        self.U, self.V = _knots("u", U, self.p, nu), _knots("v", V, self.q, nv)
        self.w = np.ones((nu, nv)) if w is None else np.array(w, float).reshape(nu, nv)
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
        self.base, self.T = self, sp.identity(nu * nv, format="csr")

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
        k = _core.Model()
        k.add(self.p, self.q, self.U, self.V, self.w.ravel(), self.P.ravel(), self.p + 1, self.q + 1)
        return k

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
        uv = np.atleast_2d(np.asarray(uv, float))
        lo, hi = np.array([self.U[0], self.V[0]]), np.array([self.U[-1], self.V[-1]])
        bad = np.any(~((uv >= lo) & (uv <= hi)), axis=1)
        if bad.any():
            raise ValueError(f"point (u, v) = {tuple(uv[bad.argmax()])} outside the patch, which goes from {tuple(lo)} to {tuple(hi)}")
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
        return self.functions(uv)[0] @ (self.P.reshape(-1, 3) if field is None else np.asarray(field, float))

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
    def refine(self, degree=None, elements=(1, 1), knots=((), ())):
        r"""Raise the degrees and insert knots without changing the surface.

        Parameters
        ----------
        degree : tuple of int, optional
            New degrees, not smaller than the present ones. Unchanged by default.
        elements : tuple of int, optional
            Number of equal parts into which every element is divided along u and v.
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
        degree = degree or (self.p, self.q)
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
        r = Patch(*degree, *new, P.reshape(shape + (3,)), w, np.array(dP).reshape((-1,) + shape + (3,)), np.array(dw).reshape((-1,) + shape), self.names)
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
        b, w, P = self.base, self.w.ravel(), self.P.reshape(-1, 3)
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
        return Patch(self.p, self.q, self.U, self.V, np.asarray(P, float).reshape(self.P.shape), self.w if w is None else w)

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
        return model.nurbs_face(self.P.tolist(), self.p, self.q, self.U.tolist(), self.V.tolist(), self.w.tolist())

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
        return cls(*s.degrees, *s.knots, s.points, s.weights, np.moveaxis(s.d_points, 3, 0), np.moveaxis(s.d_weights, 2, 0), s.names)

    @classmethod
    def from_face(cls, face, shape=None):
        r"""Read a face of structCAD, with the exact derivatives of its control points.

        Parameters
        ----------
        face : structcad.api.Face
            Untrimmed face: bounded by four edges, without holes. Planes, cylinders, cones, spheres and tori between lines and circular
            arcs, and spline faces with their natural boundary.
        shape : structcad.Shape, optional
            For a spline face, the shape made by ``Model.nurbs_face``, whose control points are known as expressions of the parameters.
            Without it, a spline face can be read only in a model without parameters.

        Returns
        -------
        Patch
            Rational patch of the lowest degrees that represent the face; `dP` and `dw` belong to the parameters of the model.

        Raises
        ------
        ValueError
            If the face is trimmed, has holes or poles, or its shape or derivatives cannot be represented exactly.

        See Also
        --------
        refine : Needed before the analysis, because a plane has the degrees 1, 1.

        Notes
        -----
        An arc of the angle :math:`2\theta` with the end points :math:`P_0, P_2` and the middle point :math:`M` has the homogeneous control points

        .. math::

            (P_0, 1), \quad ((1 + c) M - C,\; c), \quad (P_2, 1), \qquad c = \cos\theta = \frac{h^2 - s^2}{h^2 + s^2},

        with the middle of the chord :math:`C`, its half length :math:`h` and the rise :math:`s = |M - C|`. Arcs of more than 120 degrees are raised to degree
        3, where the weights stay positive up to 240 degrees. Cylinders and cones are ruled between two arcs, and spheres and tori turn one
        arc around the axis of the others. These formulas are analytic functions of the corner points and edge middles, whose derivatives
        structCAD gives; they are carried through by complex steps [1]_, exact to rounding. The result is compared with the
        surface and the area of the face.

        References
        ----------
        .. [1] W. Squire and G. Trapp, "Using complex variables to estimate derivatives of real functions", *SIAM Review* 40 (1998) 110-112.
           doi:10.1137/S003614459631241X
        """
        from ._cad import read_face
        return cls(*read_face(face, shape))
