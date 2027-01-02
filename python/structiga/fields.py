r"""Fields over a shell: fibre angles, thicknesses and offsets that change from place to place, with exact derivatives.

A field takes the place of a number in :class:`structiga.Ply`: ``Ply(h, ..., angle=field)``. A laminate with a field has other stiffnesses at every point, see :class:`structiga.section.VaryingLaminate`.
:class:`SplineField` is given by control values, :class:`FunctionField` by a function of the position. Fields can be added and multiplied, with numbers and with each other, so that the plies of a laminate can share
one field: ``theta`` and ``-theta``. :func:`structiga.steered_thickness` gives the thickness that belongs to steered tows.

Notes
-----
The gradients of all results contain a member ``fields``, ``{name: derivatives with respect to the control values}``. It costs no more for hundreds of values than for one: the kernel gives the derivatives of the result
with respect to the stiffness at every quadrature point, which are multiplied by the transposed matrix of the functions of the field.
"""
import inspect
import warnings

import numpy as np
import scipy.sparse as sp

from ._fixed import Fixed
from .section import Value, _rates

__all__ = ["Field", "SplineField", "FunctionField", "PlaneChart", "CylinderChart", "steered_thickness"]


class _Place:
    """Points of a patch: parameters, positions and base vectors of the surface."""

    def __init__(self, patch, uv):
        self.patch, self.uv = patch, patch._places(uv)
        self.R, X = patch.functions(self.uv), patch.P.reshape(-1, 3)
        self.size = np.ptp(X, 0).max()                          # for difference quotients
        self.seen = {}                                          # values of spline fields at these points
        self.X, self.A = self.R[0] @ X, np.stack([self.R[1] @ X, self.R[2] @ X], 1)

    def to_net(self, G, k=0):
        """Derivatives with respect to control points and weights from those with respect to the positions (k = 0), or to their derivatives k = 1 to 5 as in Patch.functions."""
        from .supports import _by_weights
        X = self.patch.P.reshape(-1, 3)
        return self.R[k].T @ G, _by_weights(self.patch, self.R, k, G, X)


class _Sink:
    """Collects the derivatives of one number: with respect to named numbers, control values, the positions of the points and their base vectors, and their parameters (u, v)."""

    def __init__(self, place):
        self.own, self.fields, self.X, self.A, self.uv = {}, {}, np.zeros_like(place.X), np.zeros_like(place.A), np.zeros((len(place.X), 2))

    def number(self, name, v):
        self.own[name] = self.own.get(name, 0.0) + float(v)

    def values(self, name, v):
        self.fields[name] = self.fields.get(name, 0.0) + v


def _constant(x):
    return x if isinstance(x, Field) else _Number(x)


class Field(Fixed):
    """Number that changes over a shell. Not used directly: see :class:`SplineField` and :class:`FunctionField`.

    Sums, differences and products with numbers, :class:`structiga.Value` and other fields are fields again.
    """

    parts, spatial = (), False                                  # spatial: depends on the position, not on (u, v) alone

    _by_user = False                                             # contains a function of the user, whose derivative may be refused

    def __add__(self, o):
        return _Expression((self, _constant(o)), lambda a, b: a + b, lambda a, b: (np.ones_like(a), np.ones_like(b)), "({} + {})")

    __radd__ = __add__

    def __mul__(self, o):
        return _Expression((self, _constant(o)), lambda a, b: a * b, lambda a, b: (b, a), "{} * {}")

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, o):
        return self + _constant(o) * -1.0

    def __rsub__(self, o):
        return self * -1.0 + o

    def __truediv__(self, o):
        if isinstance(o, Field):
            raise TypeError("division by a field is not defined")
        return self * (Value(1 / o, {n: -r / o**2 for n, r in _rates(o).items()}))

    def bases(self):
        """The named fields of which this one is made.

        Returns
        -------
        dict
            ``{name: field}``.

        Raises
        ------
        ValueError
            If two different fields have the same name.
        """
        r = {}
        for p in self.parts:
            for n, f in p.bases().items():
                if r.setdefault(n, f) is not f:
                    raise ValueError(f"two different fields have the name {n!r}")
        return r

    def at(self, patch, uv):
        """Values at points of a patch.

        Parameters
        ----------
        patch : Patch
            The surface.
        uv : array_like
            Parameters of the points, shape (m, 2).

        Returns
        -------
        numpy.ndarray
            Shape (m,).
        """
        return self._at(_Place(patch, uv))[0]

    def replaced(self, **values):
        """The same field with other control values.

        Parameters
        ----------
        **values
            New control values by the names of the fields. Names that do not belong to this field have no effect.

        Returns
        -------
        Field
            New field.
        """
        return self._replaced(values, {})

    def _replaced(self, values, done):
        if id(self) not in done:
            done[id(self)] = self._new(values, done)
        return done[id(self)]


def _names(f):
    """Names of a field that ``with_fields`` can give other values, and those of the numbers in it, a Value, that keep theirs."""
    own, fixed = {n for n in (getattr(f, "name", None),) if n} | set(getattr(f, "numbers", ())), set(getattr(f, "rates", ())) if isinstance(f, _Number) else set()
    for x in getattr(f, "given", {}).values():
        fixed |= set(_rates(x))
    for p in f.parts:
        a, b = _names(p)
        own, fixed = own | a, fixed | b
    return own, fixed


def _renewed(x, values, done):
    """The fields in the arguments of a call with other values."""
    if isinstance(x, (list, tuple)):
        return type(x)(_renewed(y, values, done) for y in x)
    if isinstance(x, dict):
        return {k: _renewed(y, values, done) for k, y in x.items()}
    return x._replaced(values, done) if isinstance(x, Field) else x


class _Number(Field):
    def __init__(self, value):
        self.value, self.rates = float(value), _rates(value)
        if not np.isfinite(self.value):
            raise ValueError(f"the number {value} in a field is not finite")

    def __repr__(self):
        return f"{self.value:g}"

    def _new(self, values, done):
        return self

    def _at(self, p):
        def back(g, sink):
            for n, r in self.rates.items():
                sink.number(n, r * np.sum(g))
        return np.full(len(p.X), self.value), back

    def _slope(self, p):
        return np.zeros((len(p.X), 2)), lambda G, sink: None


class _Expression(Field):
    """Smooth function f of other fields, with its derivatives df. Both must take complex numbers."""

    def __init__(self, parts, f, df, form, check=None, steering=None):
        self.parts, self.f, self.df, self.form, self.check, self.steering = tuple(parts), f, df, form, check, steering
        self.spatial = any(p.spatial for p in parts)

    def __repr__(self):
        return self.form.format(*self.parts)

    @property
    def _by_user(self):
        return any(p._by_user for p in self.parts)

    def _new(self, values, done):
        return _Expression([p._replaced(values, done) for p in self.parts], self.f, self.df, self.form, self.check, self.steering)

    def _at(self, p):
        v, backs = zip(*[q._at(p) for q in self.parts])
        if self.check and len(p.X):
            self.check(self, p, *v)
        d = self.df(*v)

        def back(g, sink):
            for b, x in zip(backs, d):
                b(g * x, sink)
        return self.f(*v), back

    def _slope(self, p):
        (v, backs), (s, sbacks) = (zip(*[getattr(q, k)(p) for q in self.parts]) for k in ("_at", "_slope"))
        d = self.df(*v)

        def back(G, sink):
            for b, x in zip(sbacks, d):
                b(G * x[:, None], sink)
            for k, b in enumerate(backs):                       # change of the derivatives df with the parts
                w = [x.astype(complex) for x in v]
                w[k] = w[k] + 1e-30j
                b(sum(np.imag(x) / 1e-30 * np.sum(G * t, 1) for x, t in zip(self.df(*w), s)), sink)
        return sum(x[:, None] * t for x, t in zip(d, s)), back


def _jacobian(f, X, what):
    """Derivative of a function of positions by complex steps, shape (m, ..., 3), checked against central differences. The function must be made of analytic functions."""
    r = []
    v = np.asarray(f(X))
    h = 1e-5 * max(np.ptp(X, 0).max(), 1e-3 * np.abs(X).max(), 1e-300)
    for k in range(3):
        e = np.eye(3)[k]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", np.exceptions.ComplexWarning if hasattr(np, "exceptions") else np.ComplexWarning)
                y = np.asarray(f(X + 1e-30j * e))
        except (TypeError, ValueError, Warning) as error:
            raise ValueError(f"{what}: the derivative with respect to the position is needed, but the function does not take complex numbers ({error}). Use analytic functions, not abs or arctan2, or give `derivative`") from None
        d = np.imag(y) / 1e-30
        c = (np.asarray(f(X + h * e)) - np.asarray(f(X - h * e))) / (2 * h)
        size = max(np.abs(c).max(initial=0), 1e-4 * np.abs(v).max(initial=0) / max(h * 1e5, 1e-300))
        off = np.abs(c - d) > 1e-3 * size                       # kinks give a few such points, a lost derivative gives many
        if off.mean() > 0.2:
            raise ValueError(f"{what}: the derivative by a complex step differs from the difference quotient at {off.mean():.0%} of the points: the function is not analytic (abs, conj, real); give `derivative`")
        r.append(d)
    return np.stack(r, -1)


class PlaneChart:
    """Coordinates of a :class:`SplineField` in a plane: the projections of the position on two vectors.

    Parameters
    ----------
    origin : array_like
        Point with the coordinates (0, 0), shape (3,). (0, 0, 0) by default.
    e1, e2 : array_like
        Unit vectors of the two coordinates, shape (3,). By default e1 is (1, 0, 0), e2 is (0, 1, 0).
    """

    def __init__(self, origin=(0, 0, 0), e1=(1, 0, 0), e2=(0, 1, 0)):
        self.origin, self.E = np.array(origin, float).reshape(3), np.array([e1, e2], float).reshape(2, 3)

    def __call__(self, X):
        """Coordinates of positions, shape (m, 2)."""
        return (X - self.origin) @ self.E.T

    def derivative(self, X):
        """Derivatives of the coordinates with respect to the positions.

        Parameters
        ----------
        X : array_like
            Positions, shape (m, 3).

        Returns
        -------
        numpy.ndarray
            Shape (m, 2, 3).
        """
        return np.broadcast_to(self.E, (len(X), 2, 3))


class CylinderChart:
    """Coordinates of a :class:`SplineField` around an axis: the angle (radians, from 0 to 2 pi) and the distance along the axis.

    Parameters
    ----------
    origin : array_like
        Point on the axis with the distance 0, shape (3,). (0, 0, 0) by default.
    axis : array_like
        Direction of the axis, shape (3,). (0, 1, 0) by default.
    zero : array_like
        Direction of the angle 0; its part normal to the axis counts, shape (3,). (0, 0, 1) by default.
    """

    def __init__(self, origin=(0, 0, 0), axis=(0, 1, 0), zero=(0, 0, 1)):
        self.origin, a, z = (np.array(x, float).reshape(3) for x in (origin, axis, zero))
        self.a = a / np.linalg.norm(a)
        z = z - self.a * (z @ self.a)
        if not np.linalg.norm(z) > 1e-9:
            raise ValueError("the direction of the angle 0 lies along the axis")
        self.z = z / np.linalg.norm(z)
        self.y = np.cross(self.a, self.z)

    def _polar(self, X):
        r = X - self.origin
        x, y = r @ self.z, r @ self.y
        q = x * x + y * y
        if not q.min(initial=1) > 1e-18 * max(q.max(initial=0), 1e-300):
            raise ValueError("a point of the shell lies on the axis of the chart, where the angle is not defined")
        return r, x, y, q

    def __call__(self, X):
        """Coordinates of positions, shape (m, 2)."""
        r, x, y, _ = self._polar(X)
        t = np.arctan2(y, x) % (2 * np.pi)
        return np.stack([np.where(t > 2 * np.pi - 1e-9, 0.0, t), r @ self.a], 1)

    def derivative(self, X):
        """Derivatives of the coordinates with respect to the positions.

        Parameters
        ----------
        X : array_like
            Positions, shape (m, 3).

        Returns
        -------
        numpy.ndarray
            Shape (m, 2, 3).
        """
        _, x, y, q = self._polar(X)
        return np.stack([(x[:, None] * self.y - y[:, None] * self.z) / q[:, None], np.broadcast_to(self.a, X.shape)], 1)


class SplineField(Field):
    r"""Field given by control values with B-splines of its own, usually much coarser than those of the displacements.

    Parameters
    ----------
    name : str
        Name, under which the gradients have the derivatives. The same object may be used for several plies and shells.
    values : array_like
        Control values, shape (n, m) or (n,) for a field that changes with the first coordinate only. Angles in degrees.
    degree : int or tuple of int, optional
        Degrees along both coordinates, 2 by default, and less if there are too few values. Degree 1 is linear between the values.
    knots : tuple of array_like, optional
        Clamped knots from 0 to 1 for both coordinates. By default elements of equal size.
    chart : callable, optional
        Function that gives the two coordinates of positions, shape (m, 3) -> (m, 2), such as :class:`PlaneChart` or :class:`CylinderChart`. One field can then go on over many shells. By default the coordinates
        are the parameters (u, v) of the patch, from 0 to 1 over the whole patch: the field then moves with the surface. An own chart needs a method ``derivative``, or must be made of analytic functions.
    domain : tuple, optional
        With a chart: ``((first, last), (first, last))`` of the coordinates that belong to the ends of the splines.
    periodic : tuple of bool, optional
        Close the field along a coordinate, as around a cylinder: the splines then have no ends there, and `knots` are not possible. (False, False) by default.

    Raises
    ------
    ValueError
        If the values, the degrees and the knots do not fit, or, at the use, if a point lies outside the domain.

    See Also
    --------
    FunctionField : Fields from formulas.
    steered_thickness : Thickness that belongs to a field of angles.

    Notes
    -----
    :math:`f(s, t) = \sum_{ij} N_i(s) N_j(t)\, c_{ij}`. The functions are not negative and their sum is one, so a field lies between its smallest and largest control value: bounds of the control values are bounds of
    the field. Along a coordinate with ends, the first and the last control value are the values at the ends.

    A field with its own chart stays in space when the surface moves, so the gradients for the geometry contain its slope.

    Between two knots the field is smooth, at a knot of degree 1 its slope jumps. Elements that the outline of a trimmed face cuts are divided at the knots of a field without a chart, so that the points add up what
    the moving outline sweeps. The knots of a field with a chart lie anywhere in the elements: with degree 1 the derivatives for a moving hole were wrong by 1e-4 on 5 x 5 elements; take degree 2 or more there.

    Examples
    --------
    A plate with fibres that turn from 0 degrees in the middle to 45 degrees at both ends:

    >>> import numpy as np, structiga as si
    >>> theta = si.SplineField("theta", [45.0, 0.0, 45.0], degree=1)
    >>> ply = dict(E1=181e9, E2=10.27e9, nu12=.28, G12=7.17e9, G13=7.17e9, G23=7.17e9, rho=1600)
    >>> s = si.Laminate([si.Ply(1e-3, angle=a, **ply) for a in (theta, -theta, -theta, theta)])
    >>> plate = si.Patch([[[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]]], 1).refine((3, 3), (6, 6))
    >>> shell = si.Shell(plate, s)
    >>> shell.section_at([(0, .5), (.25, .5), (.5, .5)]).angle[:, 0].round(6).tolist()
    [45.0, 22.5, 0.0]
    >>> for e in ("u0", "u1", "v0", "v1"):
    ...     shell.fix(e)
    >>> shell.frequencies(1).gradient(0).fields["theta"].shape
    (3,)
    """

    _FIXED = {"values": "Use with_fields of the shell or structure, or make a new field."}

    def __init__(self, name, values, degree=2, knots=None, chart=None, domain=None, periodic=(False, False)):
        self.name, self.values = str(name), np.array(values, float)
        self._shape = self.values.shape
        if self.values.ndim not in (1, 2) or not self.values.size or not np.all(np.isfinite(self.values)):
            raise ValueError(f"field {name!r}: finite control values of the shape (n, m) or (n,) are needed, got the shape {self._shape}")
        n = self._shape if len(self._shape) == 2 else self._shape + (1,)
        degree = (degree, degree) if np.ndim(degree) == 0 else tuple(degree)
        self.periodic = (bool(periodic), False) if np.ndim(periodic) == 0 else tuple(map(bool, periodic))
        self.degree, self.knots, given = [], [], (None, None) if knots is None else knots
        for k, (m, p, U, closed) in enumerate(zip(n, degree, given, self.periodic)):
            if not 0 <= int(p) <= 5:
                raise ValueError(f"field {name!r}: degree {p}, 0 to 5 is possible")
            if closed:
                if U is not None or m < p + 1:
                    raise ValueError(f"field {name!r}: a closed coordinate takes no knots and at least {p + 1} values for the degree {p}, got {m}")
                U = np.arange(-p, m + p + 1) / m
            elif U is None:
                p = min(int(p), m - 1)
                U = np.r_[np.zeros(p), np.linspace(0, 1, m - p + 1), np.ones(p)]
            U = np.array(U, float)
            if not closed and (len(U) != m + p + 1 or np.any(np.diff(U) < 0) or np.any(U[:p + 1] != 0) or np.any(U[-p - 1:] != 1)):
                raise ValueError(f"field {name!r}: {len(U)} knots along coordinate {k + 1}: {m} values of the degree {p} need {m + p + 1}, clamped and from 0 to 1")
            self.degree.append(int(p)), self.knots.append(U)
        self._n = n
        self.chart, self.spatial = chart, chart is not None
        if (chart is None) != (domain is None):
            raise ValueError(f"field {name!r}: a chart and its domain belong together")
        self.domain = None if domain is None else np.array(domain, float).reshape(2, 2)
        if domain is not None and not np.all(self.domain[:, 1] > self.domain[:, 0]):
            raise ValueError(f"field {name!r}: domain {domain}: the last coordinate must be above the first")
        self._fix()

    def __repr__(self):
        return self.name

    def bases(self):
        """The field itself by its name.

        Returns
        -------
        dict
            ``{name: field}``.
        """
        return {self.name: self}

    def _new(self, values, done):
        if self.name not in values:
            return self
        v, new = np.array(values[self.name], float), self._loose()
        if v.size != self.values.size or not np.all(np.isfinite(v)):
            raise ValueError(f"field {self.name!r}: {v.size} new values, {self.values.size} finite ones are needed")
        new.values = v.reshape(self._shape)
        new._fix()
        return new

    def _coordinates(self, p):
        """Coordinates from 0 to 1, and their derivatives with respect to the position or, without a chart, (u, v)."""
        if self.chart is None:
            lo, hi = np.array([p.patch.U[0], p.patch.V[0]]), np.array([p.patch.U[-1], p.patch.V[-1]])
            return (p.uv - lo) / (hi - lo), None, 1 / (hi - lo)
        lo, size = self.domain[:, 0], np.diff(self.domain, axis=1)[:, 0]
        s = (np.asarray(self.chart(p.X), float) - lo) / size
        for k, closed in enumerate(self.periodic):
            s[:, k] = s[:, k] % 1.0 if closed else s[:, k]
        out = np.maximum(-s, s - 1).max(1)
        if out.max(initial=0) > 1e-7 and (out > 1e-7).any():
            i = int(out.argmax())
            raise ValueError(f"field {self.name!r}: the point {p.X[i].round(9).tolist()} has the coordinates {(lo + s[i] * size).tolist()}, outside of the domain {self.domain.tolist()}")
        return np.clip(s, 0, 1), size, None

    def _basis(self, s, d=(0, 0)):
        """Matrix of the functions, or of their derivatives of the order d, at coordinates."""
        from .interlaminar import _rows, _values
        N = []
        for k, (U, q, m, closed) in enumerate(zip(self.knots, self.degree, self._n, self.periodic)):
            if q < d[k] or not len(s):
                N.append(sp.csr_matrix((len(s), m)))
                continue
            x = s[:, k]
            B = _derivatives(U, q, x, d[k]) if d[k] else _values(U, q, x, 0)
            if closed:                                          # the functions that leave at the end come in at the start
                n = B.shape[1]
                B = B @ sp.csr_matrix((np.ones(n), (np.arange(n), (np.arange(n) - q) % m)), shape=(n, m))
            N.append(sp.csr_matrix(B))
        return _rows(*N)

    def _direction(self, p):
        """Derivatives of the coordinates with respect to the position, shape (m, 2, 3), in units of the domain."""
        c = self.chart
        D = np.asarray(c.derivative(p.X), float) if hasattr(c, "derivative") else _jacobian(c, p.X, f"chart of the field {self.name!r}")
        return D / np.diff(self.domain, axis=1)[None]

    def _at(self, p):
        if id(self) in p.seen:                                  # the plies of a laminate share a few fields; `back` keeps the field alive
            return p.seen[id(self)]
        s, _, _ = self._coordinates(p)
        c, N, slope = self.values.ravel(), self._basis(s), []

        def back(g, sink):
            sink.values(self.name, (N.T @ g).reshape(self._shape))
            if self.spatial:
                if not slope:
                    ds = np.stack([self._basis(s, d) @ c for d in ((1, 0), (0, 1))], 1)
                    slope.append(np.einsum("mi,mik->mk", ds, self._direction(p)))
                sink.X += g[:, None] * slope[0]
        p.seen[id(self)] = N @ c, back
        return p.seen[id(self)]

    def _slope(self, p):
        s, _, scale = self._coordinates(p)
        c, N = self.values.ravel(), [self._basis(s, d) for d in ((1, 0), (0, 1))]
        ds = np.stack([n @ c for n in N], 1)
        if not self.spatial:
            def back(G, sink):
                sink.values(self.name, (N[0].T @ (G[:, 0] * scale[0]) + N[1].T @ (G[:, 1] * scale[1])).reshape(self._shape))
            return ds * scale, back
        D = self._direction(p)
        T = np.einsum("mik,mak->mia", D, p.A)                   # d s_i / d (u, v)_a

        def back(G, sink):
            q = np.einsum("mia,ma->mi", T, G)
            sink.values(self.name, (N[0].T @ q[:, 0] + N[1].T @ q[:, 1]).reshape(self._shape))
            sink.A += np.einsum("ma,mi,mik->mak", G, ds, D)
            H = np.stack([np.stack([self._basis(s, (2 - i - j, i + j)) @ c for j in (0, 1)], 1) for i in (0, 1)], 1)
            sink.X += np.einsum("mi,mij,mjk->mk", q, H, D)
            sink.X += _curved(lambda X: np.einsum("mi,mik->mk", ds, self._direction(_At(X))), p, G)
        return np.einsum("mi,mia->ma", ds, T), back


def _derivatives(U, p, x, k):
    """Derivatives of the order k of B-splines at places in any order."""
    from scipy.interpolate import BSpline
    D = BSpline(U, np.eye(len(U) - p - 1), p).derivative(k)
    return sp.csr_matrix(BSpline.design_matrix(x, D.t, D.k) @ sp.csr_matrix(D.c[:len(D.t) - D.k - 1]))


class _At:
    def __init__(self, X):
        self.X = X


def _curved(grad, p, G):
    """Derivative of sum(G_a A_a . grad(X)) with respect to X: a difference quotient of the sixth order of the exact gradient of a field in space. Only the curvature of fibre paths needs it."""
    v = np.einsum("ma,mak->mk", G, p.A)
    h = 2e-3 * p.size
    r = np.zeros_like(p.X)
    for k in range(3):
        e = h * np.eye(3)[k]
        r[:, k] = sum(w * np.sum(v * (grad(p.X + n * e) - grad(p.X - n * e)), 1) for n, w in ((1, 45), (2, -9), (3, 1))) / (60 * h)
    return r


class FunctionField(Field):
    r"""Field given by a function of the position.

    Parameters
    ----------
    f : callable
        ``f(x, **numbers)`` with positions x of the shape (m, 3), returns m values. Angles in degrees.
    derivative : callable, optional
        ``derivative(x, **numbers)``, the derivatives with respect to the position, shape (m, 3). By default they are found by complex steps, which are exact if the function is made of analytic functions; this is
        checked at the first gradient. Only the gradients for the geometry need them.
    **numbers
        Further arguments of the function. They are design parameters with these names; their derivatives are found by complex steps. A :class:`structiga.Value` has the names of its own parameters.

    Raises
    ------
    ValueError
        At the use, if the function returns values of the wrong shape or not finite, or if its derivative is needed and cannot be found.

    See Also
    --------
    SplineField : Fields from control values.

    Examples
    --------
    The angle grows from T0 in the middle of a plate of the length 1 to T1 at its ends:

    >>> import numpy as np, structiga as si
    >>> theta = si.FunctionField(lambda x, T0, T1: T0 + (T1 - T0) * 2 * np.sqrt((x[:, 0] - .5)**2), T0=0.0, T1=75.0)
    >>> theta.numbers
    {'T0': 0.0, 'T1': 75.0}
    """

    spatial = True

    _by_user = True

    def __init__(self, f, derivative=None, **numbers):
        if not callable(f) or not (derivative is None or callable(derivative)):
            raise TypeError(f"FunctionField(f, **numbers): a function of the positions is needed, and its numbers by name, FunctionField(f, a=60.0), not {(derivative if callable(f) else f)!r}")
        try:
            inspect.signature(f).bind(None, **numbers)
        except TypeError as e:
            raise TypeError(f"the function of a field is called as f(x, {', '.join(f'{n}={v:g}' for n, v in numbers.items())}), but: {e}") from None
        except ValueError:                                      # functions in C have no signature
            pass
        self.f, self.derivative, self.given = f, derivative, dict(numbers)
        self.numbers = {n: float(v) for n, v in numbers.items()}
        self.rates = {n: _rates(v) or {n: 1.0} for n, v in numbers.items()}

    def __repr__(self):
        return f"FunctionField({', '.join(f'{n}={v:g}' for n, v in self.numbers.items())})"

    def _new(self, values, done):
        if not any(n in values for n in self.numbers):
            return self
        return FunctionField(self.f, self.derivative, **{n: float(values[n]) if n in values else v for n, v in self.given.items()})

    def _value(self, X, **other):
        v = np.asarray(self.f(X, **{**self.numbers, **other}))
        if v.ndim == 0:
            v = np.full(len(X), v)
        if v.shape != (len(X),):
            raise ValueError(f"the function of a field returns the shape {v.shape} for {len(X)} points, ({len(X)},) is needed")
        return v

    def _gradient(self, X, **other):
        if self.derivative is not None:
            return np.asarray(self.derivative(X, **{**self.numbers, **other}), float).reshape(len(X), 3)
        return _jacobian(lambda x: self._value(x, **other), X, "field given by a function")

    def _change(self, X, n):
        """Derivative with respect to a number."""
        try:
            v = self._value(X, **{n: self.numbers[n] + 1e-30j})
        except TypeError as e:
            raise ValueError(f"the function of a field does not take a complex {n}, which its derivative needs: {e}") from None
        return np.imag(v) / 1e-30

    def _at(self, p):
        v = self._value(p.X)
        if np.iscomplexobj(v) or not np.all(np.isfinite(v)):
            i = int(np.flatnonzero(~np.isfinite(v))[0]) if not np.all(np.isfinite(v)) else 0
            raise ValueError(f"the function of a field returns {v[i]} at {p.X[i].tolist()}")

        def back(g, sink):
            for n, r in self.rates.items():
                x = float(self._change(p.X, n) @ g)
                for m, q in r.items():
                    sink.number(m, x * q)
            sink.X += g[:, None] * self._gradient(p.X)
        return v.astype(float), back

    def _slope(self, p):
        D = self._gradient(p.X)

        def back(G, sink):
            for n, r in self.rates.items():                     # mixed derivative: a difference of the exact derivative for the number
                v = np.einsum("ma,mak->mk", G, p.A)
                h = 2e-3 * p.size / max(np.linalg.norm(v, axis=1).max(), 1e-300)
                x = sum(w * float(np.sum(self._change(p.X + k * h * v, n) - self._change(p.X - k * h * v, n))) for k, w in ((1, 45), (2, -9), (3, 1))) / (60 * h)
                for m, q in r.items():
                    sink.number(m, x * q)
            sink.A += G[..., None] * D[:, None]
            sink.X += _curved(self._gradient, p, G)
        return np.einsum("mk,mak->ma", D, p.A), back


def steered_thickness(h, angle, axis=0.0, most=80.0):
    r"""Thickness of a ply of steered tows of constant width without gaps, with their overlaps smeared.

    Parameters
    ----------
    h : float, Value or Field
        Thickness where the tows run along the `axis`.
    angle : Field
        Fibre angle (degrees), which should change along the `axis` only.
    axis : float, optional
        Direction along which the fibre angle changes, as an angle from the material direction (degrees). The courses are copies of one path, shifted across this axis. 0 by default.
    most : float, optional
        Largest angle between tows and axis that is accepted (degrees), 80 by default, where the thickness is 5.8 times `h`.

    Returns
    -------
    Field
        The thickness, for ``Ply(h=...)``.

    Raises
    ------
    ValueError
        At the use, if an angle between tows and axis is above `most`.

    Warns
    -----
    RuntimeWarning
        At the use, if the angle changes across the axis: the formula does not hold there.

    Notes
    -----
    Courses of the width w that are shifted by the distance s across the axis have the normal distance :math:`s \cos\varphi` where they make the angle :math:`\varphi` with the axis. The mean number of layers is
    :math:`w / (s \cos\varphi)`, so

    .. math::

        t(\varphi) = \frac{h}{\cos\varphi} .

    The same follows from the conservation of the tows: the fibre flow :math:`t\, (\cos\varphi, \sin\varphi)` has no sources, and if the angle changes with the coordinate along the axis alone,
    :math:`(t \cos\varphi)' = 0`. With an angle that changes in both directions, the flow of shifted courses is another one, and tows must be cut or overlap more.
    The real overlaps are steps of a whole tow; smeared, they are right for shells much larger than a tow.
    """
    if not isinstance(angle, Field):
        raise ValueError(f"steered_thickness needs a field of angles, got {angle!r}")
    k = np.pi / 180

    def check(field, p, h_, a):
        worst = int(np.argmax(np.abs((a - axis + 180) % 360 - 180)))
        if abs((a[worst] - axis + 180) % 360 - 180) > most:
            raise ValueError(f"steered_thickness: the fibres make an angle of {a[worst] - axis:.4g} degrees with the axis at {p.X[worst].round(6).tolist()}, more than {most:g}")
    return _Expression((_constant(h), angle), lambda h, a: h / np.cos((a - axis) * k), lambda h, a: (1 / np.cos((a - axis) * k), h * k * np.sin((a - axis) * k) / np.cos((a - axis) * k)**2), "steered_thickness({}, {})", check, float(axis))
