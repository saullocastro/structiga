r"""Loads whose numbers change from place to place, or whose total is given: what ``add_pressure``, ``add_surface_force`` and ``add_edge_force`` make of functions and of ``total=True``.

Notes
-----
The virtual work of a force of constant direction is :math:`\sum_q w_q J_q\, f(X_q) \cdot \psi_q / L` with the virtual displacement :math:`\psi`, and :math:`L = \sum_q w_q J_q` for a total, 1 otherwise. A function belongs to the
places of the reference surface: when a design parameter moves the surface, the numbers are those at the new places. All of this is in the gradients. A pressure is handed to the kernel with its values at the quadrature points.
"""
import numpy as np
import scipy.sparse as sp

from . import gradients as gr
from .fields import Field, FunctionField, _constant, _Place, _Sink
from .joints import Curve, _Line
from .patch import _number, _vector
from .section import _rates
from .supports import _by_weights
from .transfer import _Bound, _with_d

UP = ((1, 3, 5), (2, 5, 4))                                     # derivatives along u and v of the value, _1 and _2


def changes(x):
    """Whether a number is a function of the place."""
    return callable(x) or isinstance(x, Field)


def _field(x):
    return x if isinstance(x, Field) else FunctionField(x) if callable(x) else _constant(x)


def force(x, what="force"):
    """A force: three numbers as before, or a list of fields if one of them is a function of the place."""
    if changes(x):
        raise ValueError(f"{what}: a function gives one number, and a force has three: write (0, 0, function), where the function takes the positions, an array (m, 3), and returns m values")
    if isinstance(x, (list, tuple)) and any(changes(y) for y in x):
        if len(x) != 3:
            raise ValueError(f"{what} with {len(x)} members: three (x, y, z) are needed, numbers or functions of the place")
        return [_field(y if changes(y) else _number(y, what)) for y in x]
    return _vector(x, what)


def pressure(x):
    """A pressure: a number as before, or a field."""
    return _field(x) if changes(x) else _number(x, "pressure")


class Spread:
    """What is given: the fields, where they act (None for the surface, an edge or a Curve for every shell), and how."""

    def __init__(self, fields, where, follower=False, total=False):
        self.where, self.follower, self.total = where, follower, total
        self.fields = [f if isinstance(f, Field) else _constant(f) for f in fields]

    def _check(self, values):
        if values is not None:
            raise ValueError("a load given by a function has no values at points that could change in time: give a function of the time as its factor, or use structiga.transfer")

    def _replaced(self, values, done):
        """The same load with other values of its fields."""
        return Spread([f._replaced(values, done) for f in self.fields], self.where, self.follower, self.total)

    def _bind(self, model, shells, values=None):
        return _Spread(self, model, shells, values)


def _steady(follower, total, f, single=False):
    if follower:
        raise ValueError("a force that turns with the shell cannot change from place to place or be given by its total: give one force per length or area, or leave out follower")
    if single:
        raise ValueError("forces at single points have no length: give each point its force")
    if total and isinstance(f, list):
        raise ValueError("total=True with a function of the place: a total is spread evenly; give three numbers, or the function per length without total")


def components(f):
    """The fields of a force given by numbers with their derivatives."""
    from .section import Value
    return [Value(float(f[k]), {n: float(r[k]) for n, r in getattr(f, "rates", {}).items()}) for k in range(3)]


class Law:
    """Takes the place of a varying laminate beside a support at a point: its stiffness is that of a spring, whatever the section."""

    def __init__(self, k):
        self.k, self._parts = k, ()

    def _means(self):
        return np.array([[float(self.k), 1.0, 1.0]])

    def _from_means(self, g):
        return g

    def _pull(self, g, sink=None):
        r = type("Own", (), {})()
        r.own, r.fields, r.X, r.A = {n: float(np.sum(g[:, 0])) * x for n, x in _rates(self.k).items()}, {}, np.zeros((1, 3)), np.zeros((1, 2, 3))
        return r


class PointMass:
    """A mass at a point of a shell."""

    def __init__(self, curve, m):
        self.curve, self.m = curve, m

    def _row(self, model):
        return model.shells[self.curve.patch].patch.functions(self.curve.uv)

    def matrix(self, model):
        R, i = sp.coo_matrix(self._row(model)[0]), self.curve.patch
        k = (3 * (model._first[i] + R.col)[:, None] + np.arange(3)).ravel()
        C = sp.csr_matrix((np.repeat(R.data, 3), (np.tile(np.arange(3), len(R.col)), k)), shape=(3, model.n))
        return float(self.m) * (C.T @ C)

    def gravity(self, model):
        """Pairs of the weights on the shell of this mass: acceleration and its derivatives."""
        return [(np.asarray(par)[:3], getattr(par, "rates", {})) for kind, _, par, _, _ in model.shells[self.curve.patch]._loads if kind == "gravity"]

    def force(self, model):
        g = sum((a for a, _ in self.gravity(model)), np.zeros(3))
        f, i = np.zeros(model.n), self.curve.patch
        f[3 * model._first[i]:3 * model._first[i + 1]] = float(self.m) * np.outer(self._row(model)[0].toarray()[0], g).ravel()
        return f

    def _work(self, model, pairs, own, value):
        """Gradient of the sum of m c . u(point) over the pairs (c, control values u)."""
        i, c = self.curve.patch, self.curve
        P, R = model.shells[i].patch, self._row(model)
        gw = sum(_by_weights(P, R, 0, float(self.m) * f[None], u) for f, u in pairs)
        moved = {n: float(self.m) * sum(float(f @ (c.d_uv[0, 0, k] * (R[1] @ u)[0] + c.d_uv[0, 1, k] * (R[2] @ u)[0])) for f, u in pairs) for k, n in enumerate(c.names)}
        return gr._embed(model, i, value, np.zeros((P.n, 3)), gw, own=own, moved=moved)

    def d_matrix(self, model, a, b):
        """Gradient of a' M b."""
        i = self.curve.patch
        x, y = (v[3 * model._first[i]:3 * model._first[i + 1]].reshape(-1, 3) for v in (a, b))
        R = self._row(model)[0]
        u, v = (R @ x)[0], (R @ y)[0]
        return self._work(model, [(v, x), (u, y)], {n: r * float(u @ v) for n, r in _rates(self.m).items()}, float(self.m) * float(u @ v))

    def d_force(self, model, a):
        """Gradient of a . weight; its value is counted with the forces."""
        i, own, pairs = self.curve.patch, {}, []
        x = a[3 * model._first[i]:3 * model._first[i + 1]].reshape(-1, 3)
        u = (self._row(model)[0] @ x)[0]
        for g, rates in self.gravity(model):
            own = gr._add(own, {n: r * float(g @ u) for n, r in _rates(self.m).items()})
            own = gr._add(own, {n: float(self.m) * float(np.asarray(r)[:3] @ u) for n, r in rates.items()})
            pairs.append((g, x))
        return self._work(model, pairs or [(np.zeros(3), x)], own, 0.0)


class _Piece:
    """The points of the load on one shell."""

    def __init__(self, shell, where):
        self.names, self.D, self.curve = (), None, where is not None
        if where is None:
            uv, self.w = shell.points
        elif isinstance(where, Curve):
            uv, self.r, self.w, self.names, self.D = where.uv, where.tangents, where.weights, where.names, where._load()
        else:
            x = _Line(shell.patch, where)
            t, self.w = shell._rules[1 - x.fixed]
            uv, self.r = x.uv(t), np.tile(np.eye(2)[1 - x.fixed], (len(t), 1))
        self.place = p = _Place(shell.patch, uv)
        self.T = np.einsum("qa,qak->qk", self.r, p.A) if self.curve else np.cross(p.A[:, 0], p.A[:, 1])
        self.J = np.linalg.norm(self.T, axis=1)


class _Spread(_Bound):
    """The load on a model."""

    def _place(self, model):
        self.normal = len(self.source.fields) == 1
        self.pieces = [_Piece(model.shells[i], w) for i, w in zip(self.shells, self.source.where)]
        self.at = [[f._at(p.place) for f in self.source.fields] for p in self.pieces]
        self.L = sum(float(p.w @ p.J) for p in self.pieces) if self.source.total else 1.0
        self.out = [None if p.curve or model.shells[i].outline is None else _Place(model.shells[i].patch, model.shells[i].outline[0]) for i, p in zip(self.shells, self.pieces)]
        self.beyond = [None if o is None else np.stack([f._at(o)[0] for f in self.source.fields], 1) for o in self.out]
        if not self.normal:
            F = np.zeros((model._first[-1], 3))
            for i, p, a in zip(self.shells, self.pieces, self.at):
                F[model._first[i]:model._first[i + 1]] += p.place.R[0].T @ ((p.w * p.J / self.L)[:, None] * np.stack([v for v, _ in a], 1))
            self.f = np.r_[F.ravel(), np.zeros(model.n - F.size)]

    def loads(self, model, outline=False):
        if not self.normal:
            return []
        kind = "field follower" if self.source.follower else "field"
        return [(i, kind, "surface", (np.zeros(0) if b is None else b[:, 0]) if outline else a[0][0], 0.0, 0.0) for i, a, b in zip(self.shells, self.at, self.beyond)]

    def force(self, model):
        return 0.0 if self.normal else self.f

    def pull(self, model, a):
        raise ValueError("a load given by a function has no values at points: its derivatives by the numbers of the function are in the gradients")

    def seats(self):
        """Pairs (shell, points, largest force) of the loads along curves."""
        return [(i, p.place.uv, max((v for v in np.stack([v for v, _ in a], 1)), key=np.linalg.norm)) for i, p, a in zip(self.shells, self.pieces, self.at) if p.curve]

    def gradient(self, model, a, d, g, b=None):
        if self.normal:
            q = np.asarray(model._k.load_adjoint(self.loads(model), [] if d is None else d, a, [] if b is None else b)[-1])
            for i, p, f, c in zip(self.shells, self.pieces, self.at, np.split(q, np.cumsum([len(p.w) for p in self.pieces])[:-1])):
                g = self._add(model, i, p, [f[0][1]], c[:, None], 0.0, 0.0, None, g)
            return g
        if b is not None:                                       # these loads keep their direction
            return g
        A = a[:3 * model._first[-1]].reshape(-1, 3)
        psi = [[R @ A[model._first[i]:model._first[i + 1]] for R in p.place.R] for i, p in zip(self.shells, self.pieces)]
        v = [np.stack([v for v, _ in f], 1) for f in self.at]
        mean = sum(float((p.w * p.J) @ np.sum(x * y[0], 1)) for p, x, y in zip(self.pieces, v, psi)) / self.L * self.source.total
        for i, p, f, x, y, o, e in zip(self.shells, self.pieces, self.at, v, psi, self.out, self.beyond):
            P, B = model.shells[i].patch, A[model._first[i]:model._first[i + 1]]
            c, w = p.w * (np.sum(x * y[0], 1) - mean) / self.L, p.w * p.J / self.L           # derivatives with respect to J and to f . psi
            n, X, moved = p.T / p.J[:, None], p.place.A, None
            if p.curve:
                G = [(c * p.r[:, k])[:, None] * n for k in (0, 1)]
                if len(p.names) and np.any(p.D):
                    Z, m = [R @ P.P.reshape(-1, 3) for R in p.place.R], np.zeros((len(p.w), 5))
                    slope = np.stack([h._slope(p.place)[0] for h in self.source.fields], 2)                  # (m, 2, 3)
                    for k in (0, 1):
                        m[:, k] = c * np.sum(n * (p.r[:, :1] * Z[UP[k][1]] + p.r[:, 1:] * Z[UP[k][2]]), 1) + w * (np.sum(slope[:, k] * y[0], 1) + np.sum(x * y[1 + k], 1))
                        m[:, 2 + k] = c * np.sum(n * X[:, k], 1)
                    m[:, 4] = c * p.J / p.w
                    moved = dict(zip(p.names, np.tensordot(m, p.D, 2).tolist()))
            else:
                G = [c[:, None] * np.cross(X[:, 1], n), c[:, None] * np.cross(n, X[:, 0])]
                if o is not None and len(e):
                    J = np.linalg.norm(np.cross(o.A[:, 0], o.A[:, 1]), axis=1)
                    moved = dict(zip(P.names, ((J * (np.sum(e * (o.R[0] @ B), 1) - mean) / self.L) @ model.shells[i].outline[1]).tolist()))
            g = self._add(model, i, p, [h for _, h in f], w[:, None] * y[0], np.stack(G, 1), _by_weights(P, p.place.R, 0, w[:, None] * x, B), moved, g)
        return g

    def _add(self, model, i, p, back, c, G, gw, moved, g):
        """Add the part of a shell: c with respect to the values of the fields, G to the base vectors."""
        sink = _Sink(p.place)
        for k, f in enumerate(back):
            f(c[:, k], sink)
        gP = 0.0
        for k, x in enumerate((sink.X, *np.moveaxis(sink.A + G, 1, 0))):
            y = p.place.to_net(x, k)
            gP, gw = gP + y[0], gw + y[1]
        return g + _with_d(model, gr._embed(model, i, 0.0, gP, gw, own=sink.own, moved=moved, fields=sink.fields), g)
