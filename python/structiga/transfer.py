r"""Loads that are measured or come from another program: pressures at points, pressures on another mesh, forces at points. Used through ``add_transfer`` of the models.

Two different things are asked for. *Pressures measured at some points* say nothing about the area to which they belong: a smooth function through them is integrated over the shell (:class:`PressurePoints`).
*Pressures or forces on a mesh* have a resultant and a moment, and they do a certain work. All three are kept to rounding, for any two meshes that need not fit (:class:`PressureMesh`, :class:`ForcePoints`).

Both are linear in the given values, so their gradients with respect to the values cost one product with a vector: :func:`d_values`.

Notes
-----
*Forces at points.* The displacement of a source point :math:`x_s` follows from that of the closest point :math:`\bar x_s` of the shell and the rotation there, as if both were joined by a rigid arm:

.. math::

    u_s = u(\bar x_s) + \theta(\bar x_s) \times (x_s - \bar x_s), \qquad \theta = c - \tfrac12 A_3 (A_3 \cdot c), \quad c = \sum_\alpha A^\alpha \times u_{,\alpha} .

This :math:`\theta` is exact for every rigid motion, and it turns the normal like the shell. The forces of the shell are those with the same virtual work, :math:`f \cdot \delta d = \sum_s f_s \cdot \delta u_s` [1]_. Since rigid motions
are reproduced exactly, the resultant and the moment are the same as well. The loads keep their direction when the shell moves.

*The geometry.* The source stays where it is in space when a design parameter moves the shell: the closest points slide, and a pressure field is taken at the new places. The gradients contain this.

References
----------
.. [1] C. Farhat, M. Lesoinne and P. Le Tallec, "Load and motion transfer algorithms for fluid/structure interaction problems with non-matching discrete interfaces: Momentum and energy conservation, optimal discretization and
   application to aeroelasticity", *Computer Methods in Applied Mechanics and Engineering* 157 (1998) 95-114. doi:10.1016/S0045-7825(97)00216-8
"""
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

from . import gradients as gr
from .supports import _by_weights

__all__ = ["PressurePoints", "PressureMesh", "ForcePoints", "d_values"]


def _array(x, shape, what):
    x = np.array(x, float)
    if x.ndim != 2 or x.shape[1] != shape or not len(x) or not np.all(np.isfinite(x)):
        raise ValueError(f"{what} of the shape {x.shape}: finite numbers of the shape (m, {shape}) are needed")
    return x


def d_values(model, a, number=0):
    """Derivative of a . (external force) with respect to the values of a transferred load, for a fixed vector a.

    Parameters
    ----------
    model : Shell or Structure
        Model with loads from ``add_transfer``.
    a : array_like
        Vector, shape (n,): with the adjoint solution of a result it gives the derivative of the result.
    number : int, optional
        Number of the load in the order in which they were added, 0 by default.

    Returns
    -------
    numpy.ndarray
        One number for every value, in their shape.

    Raises
    ------
    ValueError
        If there is no such load.
    """
    if not 0 <= number < len(model._transfers):
        raise ValueError(f"transferred load {number}: the model has {len(model._transfers)}")
    return model._transfers[number].pull(model, np.asarray(a, float).ravel())


class _Bound:
    """A source with its values on a model."""

    def __init__(self, source, model, shells, values):
        self.source, self.shells, self.values = source, shells, source._check(values)
        self._place(model)

    def again(self, model):
        """The same on a model whose surfaces have moved."""
        return type(self)(self.source, model, self.shells, self.values)

    def loads(self, model, outline=False):
        return []

    def force(self, model):
        return 0.0


class _Forces(_Bound):
    """Forces at points."""

    def _place(self, model):
        from .contact import _closest
        X, m = self.source.x, len(self.source.x)
        far, self.shell, self.uv = np.full(m, np.inf), np.zeros(m, int), np.zeros((m, 2))
        for i in self.shells:
            s = model.shells[i]
            uv = _closest(s.patch, X)[0]
            d = np.linalg.norm(s.patch.evaluate(uv) - X, axis=1)
            if s.trimmed:                                       # only where the functions belong to the shell
                full = np.unique(s.patch.element_at(s.points[0]))
                d[~np.isin(s.patch.element_at(uv), full)] = np.inf
            near = d < far * (1 - 1e-9)
            far[near], self.shell[near], self.uv[near] = d[near], i, uv[near]
        size = max(np.ptp(model.shells[i].patch.P.reshape(-1, 3), 0).max() for i in self.shells)
        reach = 0.05 * size if self.source.reach is None else self.source.reach
        if far.max() > reach:
            k = far.argmax()
            raise ValueError(f"point {k} of the source at {tuple(X[k].tolist())} is {far[k]:.3g} away from the shells, more than {reach:.3g}: check the units and the shells, or give a larger reach")
        self.distance = far
        self.f = (self.source._matrix @ self.values.ravel()).reshape(-1, 3)
        self.parts = []
        rows, cols, data = [], [], []
        for i in np.unique(self.shell):
            on = np.flatnonzero(self.shell == i)
            P = model.shells[i].patch
            R, B = P.functions(self.uv[on]), P.P.reshape(-1, 3)
            self.parts.append((i, on, R))
            # the map to the forces, a matrix (n, 3 m): the forces for unit forces along x, y, z
            for k in range(3):
                c = _arms(*(R[j] @ B for j in range(3)), self.source.x[on], np.tile(np.eye(3)[k], (len(on), 1)))
                for j, q in enumerate(c):
                    r = R[j].tocoo()
                    for a in range(3):
                        rows.append(3 * (model._first[i] + r.col) + a), cols.append(3 * on[r.row] + k), data.append(r.data * q[r.row, a])
        self.map = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(model.n, 3 * m)) @ self.source._matrix

    def force(self, model):
        return self.map @ self.values.ravel()

    def pull(self, model, a):
        return (self.map.T @ a).reshape(self.values.shape)

    def gradient(self, model, a, d, g, b=None):
        if b is not None:                                       # these loads keep their direction
            return g
        A = a[:3 * model._first[-1]].reshape(-1, 3)
        for i, on, R in self.parts:
            s = model.shells[i]
            P, x, f, B = s.patch, self.source.x[on], self.f[on], s.patch.P.reshape(-1, 3)
            b = A[model._first[i]:model._first[i + 1]]
            X, psi = [R[j] @ B for j in range(6)], [R[j] @ b for j in range(6)]
            c = _arms(*X[:3], x, f)
            dX = np.zeros((3, len(on), 3))                      # derivatives with respect to the place and the base vectors
            for j in range(3):
                for k in range(3):
                    y = [q.astype(complex) for q in X[:3]]
                    y[j][:, k] += 1e-30j
                    dX[j, :, k] = sum(np.sum(np.imag(q) * p, 1) for q, p in zip(_arms(*y, x, f), psi)) / 1e-30
            up = ((1, 3, 5), (2, 5, 4))                         # derivatives along u and v of the value, _1 and _2
            mu = np.stack([sum(np.sum(dX[j] * X[u[j]], 1) + np.sum(c[j] * psi[u[j]], 1) for j in range(3)) for u in up], 1)
            r = x - X[0]                                        # the closest points: r . A_al = 0, but at an edge only along it
            F = np.stack([np.stack([np.sum(r * X[up[k][1 + j]], 1) - np.sum(X[1 + j] * X[1 + k], 1) for k in (0, 1)], 1) for j in (0, 1)], 1)
            uv, lo, hi = self.uv[on], np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
            for k in (0, 1):
                held = (np.minimum(uv[:, k] - lo[k], hi[k] - uv[:, k]) < 1e-12 * (hi[k] - lo[k])) & (np.abs(np.sum(r * X[1 + k], 1)) > 1e-9 * np.sum(X[1 + k]**2, 1) * (hi[k] - lo[k]))
                F[held, k, :], F[held, :, k], F[held, k, k], mu[held, k] = 0, 0, 1, 0
            lam = -np.linalg.solve(np.swapaxes(F, 1, 2), mu[..., None])[..., 0]
            dX[0] -= lam[:, :1] * X[1] + lam[:, 1:] * X[2]
            dX[1] += lam[:, :1] * r
            dX[2] += lam[:, 1:] * r
            gP = sum(R[j].T @ dX[j] for j in range(3))
            gw = sum(_by_weights(P, R, j, dX[j], B) + _by_weights(P, R, j, c[j], b) for j in range(3))
            g = g + _with_d(model, gr._embed(model, i, 0.0, gP, gw), g)
        return g


def _with_d(model, part, like):
    part.d = None if like.d is None else np.zeros(model.n)
    return part


def _arms(X, A1, A2, x, f):
    """Forces that work on the displacement and its two derivatives at the places X of the shell for the forces f at x."""
    n = np.cross(A1, A2)
    J = np.sum(n * n, 1)[:, None]
    m = np.cross(x - X, f)
    m = m - n * (np.sum(n * m, 1)[:, None] / (2 * J))
    return f, np.cross(m, np.cross(A2, n) / J), np.cross(m, np.cross(n, A1) / J)


class _Field(_Bound):
    """A pressure field through values at points."""

    def _place(self, model):
        self.at = [[None if uv is None else self.source._functions(model.shells[i].patch.evaluate(uv)) for uv in (model.shells[i].points[0], None if model.shells[i].outline is None else model.shells[i].outline[0])] for i in self.shells]
        self.kind = "field follower" if self.source.follower else "field"

    def loads(self, model, outline=False):
        r = []
        for i, at in zip(self.shells, self.at):
            if not outline or at[1] is not None:
                r.append((i, self.kind, "surface", at[outline] @ self.values, 0.0, 0.0))
            else:
                r.append((i, self.kind, "surface", np.zeros(0), 0.0, 0.0))
        return r

    def _points(self, model, a, d, b=None):
        """Derivatives of the virtual work, or with b of a' KL b, with respect to the pressures at the quadrature points, for every shell."""
        q = np.asarray(model._k.load_adjoint(self.loads(model), [] if d is None else d, a, [] if b is None else b)[-1])
        return np.split(q, np.cumsum([len(at[0]) for at in self.at])[:-1])

    def pull(self, model, a, d=None):
        return sum(at[0].T @ q for at, q in zip(self.at, self._points(model, a, d)))

    def gradient(self, model, a, d, g, b=None):
        for i, q in zip(self.shells, self._points(model, a, d, b)):
            P = model.shells[i].patch
            R = P.functions(model.shells[i].points[0])[:1]
            c = q[:, None] * self.source._slope(R[0] @ P.P.reshape(-1, 3), self.values)
            g = g + _with_d(model, gr._embed(model, i, 0.0, R[0].T @ c, _by_weights(P, R, 0, c, P.P.reshape(-1, 3))), g)
        return g


class ForcePoints:
    """Forces at given points in space, transferred with the same resultant, moment and work.

    Parameters
    ----------
    x : array_like
        Positions, shape (m, 3), on the shell or near it.
    reach : float, optional
        Largest distance from the shell. By default 5 % of the size of the largest shell.

    Raises
    ------
    ValueError
        If the positions are not finite numbers of this shape.

    See Also
    --------
    structiga.Shell.add_transfer : Takes the values, the forces with the shape (m, 3).

    Notes
    -----
    The equations are at the top of this page.
    """

    def __init__(self, x, reach=None):
        self.x, self.reach = _array(x, 3, "points"), reach
        self._matrix = sp.identity(self.x.size, format="csr")

    def _check(self, values):
        v = np.array(values, float)
        if v.shape != self.x.shape or not np.all(np.isfinite(v)):
            raise ValueError(f"forces of the shape {v.shape} for {len(self.x)} points: finite numbers of the shape {self.x.shape} are needed")
        return v

    def _bind(self, model, shells, values):
        return _Forces(self, model, shells, values)


class PressureMesh:
    r"""Pressures on another surface mesh of triangles and quadrilaterals, transferred with the same resultant, moment and work.

    Parameters
    ----------
    nodes : array_like
        Positions, shape (m, 3).
    faces : array_like or list
        Numbers of the nodes of every face, three or four each. In an array of the shape (k, 4), a triangle has -1 at the end.
    at : str, optional
        ``"faces"``: one value for every face, constant on it. ``"nodes"``: one for every node, linear between them. By default what fits the number of the values when the load is added.
    divide : int, optional
        Every face is divided into divide x divide parts with their own points of force, 2 by default. More are needed if the faces are larger than the elements of the shell.
    reach : float, optional
        Largest distance from the shell. By default 5 % of the size of the largest shell.

    Attributes
    ----------
    x : numpy.ndarray
        Points at which the forces act.
    area : float
        Area of the mesh.

    Raises
    ------
    ValueError
        If the arrays do not fit.

    See Also
    --------
    structiga.Shell.add_transfer : Takes the values.

    Notes
    -----
    A positive pressure acts along the normal of the face, which is right-handed to the order of its nodes, as a pressure on a shell acts along the normal of the shell. For meshes of a flow with normals out of the body the sign
    must be changed.

    The faces are integrated by 2 x 2 Gauss points on every part, which is exact for :math:`\int p\, n\, dA` and :math:`\int x \times p\, n\, dA` of bilinear faces and pressures. The forces at these points go to the shell as
    those of :class:`ForcePoints`.
    """

    def __init__(self, nodes, faces, at=None, divide=2, reach=None):
        self.nodes, self.reach = _array(nodes, 3, "nodes"), reach
        F = [[int(k) for k in np.ravel(f) if k >= 0] for f in faces]
        if not F or not all(len(f) in (3, 4) and max(f) < len(self.nodes) for f in F):
            raise ValueError(f"faces: three or four numbers of nodes below {len(self.nodes)} are needed for each")
        if at not in (None, "faces", "nodes"):
            raise ValueError(f"at={at!r}: use 'faces' or 'nodes'")
        if int(divide) < 1:
            raise ValueError(f"divide={divide}: at least 1 is needed")
        self.faces, self._at = F, at
        q = np.array([f if len(f) == 4 else [*f, f[2]] for f in F])         # a triangle is a quadrilateral with two equal nodes
        n = int(divide)
        t = ((np.arange(n)[:, None] + .5 + np.array([-1, 1]) / np.sqrt(12)) / n).ravel()
        s, t = (a.ravel() for a in np.meshgrid(t, t, indexing="ij"))
        N = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1)
        X = self.nodes[q]
        a, b = (np.einsum("qi,fik->fqk", D, X) for D in (np.stack([t - 1, 1 - t, t, -t], 1), np.stack([s - 1, -s, s, 1 - s], 1)))
        dA = np.cross(a, b) / (4 * n * n)
        self.x, self.area = np.einsum("qi,fik->fqk", N, X).reshape(-1, 3), float(np.linalg.norm(dA, axis=2).sum())
        if not self.area > 0:
            raise ValueError("the faces have no area")
        m, k = len(self.x), len(F)
        row, face = np.arange(3 * m), np.repeat(np.arange(k), 3 * len(s))
        to_nodes = sp.csr_matrix((np.tile(N, (k, 1)).repeat(3, 0).ravel() * np.repeat(dA.ravel(), 4), (np.repeat(row, 4), np.repeat(q, 3 * len(s), 0).ravel())), shape=(3 * m, len(self.nodes)))
        self._to = dict(faces=sp.csr_matrix((dA.ravel(), (row, face)), shape=(3 * m, k)), nodes=to_nodes)
        self._matrix = self._to.get(at)

    def _check(self, values):
        v = np.array(values, float).ravel()
        sizes = {k: m.shape[1] for k, m in self._to.items()}
        kind = self._at or [k for k, n in sizes.items() if n == len(v)]
        if self._at is None and len(kind) == 2:
            raise ValueError(f"{len(v)} pressures: the mesh has as many faces as nodes, so say at='faces' or at='nodes'")
        kind = kind if self._at or not kind else kind[0]
        if not kind or len(v) != sizes[kind] or not np.all(np.isfinite(v)):
            raise ValueError(f"{len(v)} pressures for {sizes['faces']} faces and {sizes['nodes']} nodes" + (f" with at={self._at!r}" if self._at else "") + ": one finite number for each is needed")
        self._matrix = self._to[kind]
        return v

    def _bind(self, model, shells, values):
        return _Forces(self, model, shells, values)


class PressurePoints:
    r"""Pressures measured at points: a smooth field through them that acts on the whole shell.

    Parameters
    ----------
    x : array_like
        Positions, shape (m, 3), at least as many as a linear function needs.
    follower : bool, optional
        If True, the pressure acts on the deformed surface. False by default.
    smooth : float, optional
        0, the default: the field passes through all values. A positive number lets it miss them for less curvature, in units of the function :math:`\varphi` at the size of the cloud of points.

    Raises
    ------
    ValueError
        If the positions are not finite, two points coincide, or there are too few.

    See Also
    --------
    structiga.Shell.add_transfer : Takes the values, one for every point. Positive values act along the normal of the shell.

    Notes
    -----
    The field is the thin plate spline [1]_

    .. math::

        p(x) = \sum_s c_s\, \varphi(|x - x_s|) + a \cdot (1, x), \qquad \varphi(r) = r^2 \ln r, \qquad \sum_s c_s\, (1, x_s) = 0 .

    A constant or linear pressure is reproduced exactly, with its resultant and moment. If the points lie in a plane or on a line, the linear part has only the directions in it. For other pressures the resultant is that of the field, as there is no other one:
    points alone have no area. If each pressure belongs to a known area, use :class:`ForcePoints` with pressure times area. Outside the points the field is extrapolated: put points near the edges.

    The matrix of the size m x m is solved once; several hundred points are no problem.

    References
    ----------
    .. [1] J. Duchon, "Splines minimizing rotation-invariant semi-norms in Sobolev spaces", in: *Constructive Theory of Functions of Several Variables*, Lecture Notes in Mathematics 571, Springer (1977) 85-100.
       doi:10.1007/BFb0086566
    """

    def __init__(self, x, follower=False, smooth=0.0):
        self.x, self.follower = _array(x, 3, "points"), bool(follower)
        self._mid = self.x.mean(0)
        self._size = max(np.linalg.norm(self.x - self._mid, axis=1).max(), 1e-300)
        y = (self.x - self._mid) / self._size
        _, sv, V = np.linalg.svd(y, full_matrices=False)
        self._axes = V[sv > 1e-6 * max(sv[0], 1e-300)] if len(y) > 1 else np.zeros((0, 3))
        m, k = len(y), 1 + len(self._axes)
        if m < k:
            raise ValueError(f"{m} points: at least {k} are needed")
        if not smooth >= 0:
            raise ValueError(f"smooth={smooth}: it must not be negative")
        near = np.linalg.norm(y[:, None] - y[None], axis=2) + 10 * np.eye(m)
        if near.min() < 1e-9:
            raise ValueError(f"the points {np.unravel_index(near.argmin(), near.shape)} coincide")
        Q = np.hstack([np.ones((m, 1)), y @ self._axes.T])
        A = np.block([[self._phi(y, y)[0] + smooth * np.eye(m), Q], [Q.T, np.zeros((k, k))]])
        self._inverse = la.solve(A, np.eye(m + k)[:, :m], assume_a="sym")      # values -> coefficients

    @staticmethod
    def _phi(a, b, slope=False):
        d = a[:, None] - b[None]
        r2 = np.sum(d * d, 2)
        log = np.log(np.where(r2 > 0, r2, 1)) / 2
        return r2 * log, (2 * log + 1)[..., None] * d if slope else None

    def _functions(self, x):
        """Values at the points x for unit values at the sources, a matrix."""
        y = (x - self._mid) / self._size
        parts = [np.hstack([self._phi(z, (self.x - self._mid) / self._size)[0], np.ones((len(z), 1)), z @ self._axes.T]) @ self._inverse for z in np.array_split(y, max(len(y) // 4096, 1))]
        return np.concatenate(parts)

    def _slope(self, x, values):
        """Gradient of the field in space at the points x."""
        c, m = self._inverse @ values, len(self.x)
        y = (x - self._mid) / self._size
        return np.concatenate([np.einsum("qsk,s->qk", self._phi(z, (self.x - self._mid) / self._size, True)[1], c[:m]) + c[m + 1:] @ self._axes for z in np.array_split(y, max(len(y) // 4096, 1))]) / self._size

    def _check(self, values):
        v = np.array(values, float).ravel()
        if len(v) != len(self.x) or not np.all(np.isfinite(v)):
            raise ValueError(f"{len(v)} pressures for {len(self.x)} points: one finite number for each is needed")
        return v

    def _bind(self, model, shells, values):
        return _Field(self, model, shells, values)
