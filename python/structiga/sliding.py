r"""Contact with large sliding and friction: the closest points are found again in every state, on all shells of a group of opponents.

Notes
-----
The points of the shell `a` (its quadrature points, or fixed cells where it is trimmed) are watched. The opponent of a point is the closest point of the deformed opponents, wherever it lies: inside an element, at an edge, at a corner or on
the outline of a trimmed shell. The distance to a surface with its borders is a continuous function of the place, so the force has no jump where the closest point passes from an element or a shell to the next, or leaves the last one over
its edge: there it turns around the edge, as if this were rounded with half the thickness. Both sides of a shell can be touched.

With the unit vector n from the closest point y to the watched point x, half the thicknesses :math:`m_a, m_b` and the pressure factor k of :mod:`structiga.contact`, now from the shell a alone since that of a moving opponent would jump,

.. math::

    \delta = m_a + m_b - n \cdot (x - y), \qquad p = k \max(\delta, 0) .

The reference surface may lie outside the middle of the laminate: x is then the point in the middle of the faces, and :math:`m_b` contains the distance of the middle.

Friction follows Coulomb's law with the limit :math:`\tau_{max}` of the shear traction. The slip of a step is the motion between the two material points that touched at its start, projected on the tangent plane at its end. With the elastic slip
:math:`g_n` left from the steps before, which moves and turns with the opponent,

.. math::

    G = (1 - n n^T)(\Delta u_a - \Delta u_b + g_n), \qquad t = -\min\Big(k_t,\ \frac{\min(\mu p, \tau_{max})}{|G|}\Big) G, \qquad g_{n+1} = -t / k_t,

with a stiffness :math:`k_t` of the same kind as k, where the deflection of an element is that in its plane. This is the return mapping of plasticity with one implicit step [1]_. Both material points lie at the faces, not in the reference surfaces, so the friction also bends the shells. If a point starts to touch in the step, only the part of the
motion after the contact counts, in proportion to the distances. The tractions act on both shells at the same place in space, so momentum and angular momentum are kept, and rigid motions of both together cause no slip, whatever their size.

A rigid body that moves takes its material points along, :math:`x = p + u + R (X - p)`: the point that touched at the start of a step, less the elastic slip, is carried from its last pose to the new one. The force on it is the opposite of that on the
shell, with the same line of action.

The tangent and all derivatives are exact, with the motion of the closest points. They are taken from the formulas at one point by complex steps, without errors of differences.

References
----------
.. [1] P. Wriggers, *Computational Contact Mechanics*, 2nd ed., Springer, 2006. doi:10.1007/978-3-540-32609-0
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .resolution import Levels, parts, rule, spec
from .contact import SOFT, STILL, _Body, _Side, _closest, _cross, _dot, _within
from .section import _rates
from .supports import _by_weights

SMALL = 1e-30
# places of the inputs of `_law`: points and base vectors of a; six derivatives at the closest point; the same of the opponent of the last state, now; both at the last state; elastic slip; numbers; motions of an outline; body
NOW, FOOT, OLD, NOW0, FOOT0, SLIP, NUMBERS, SHIFT, SHIFT0, BODY = 0, 9, 27, 45, 54, 72, 75, 84, 86, 88
K, MU, LIMIT, MA, EA, MB, EB, EB0, KT = range(NUMBERS, NUMBERS + 9)

_norm = lambda v: np.sqrt(_dot(v, v))
_unit = lambda v: v / _norm(v)[..., None]
_v = lambda x: x[..., None]


class _Feet:
    """Closest points: numbers of the shells, places, free directions E in the (u, v) plane with the curvature of the outline, whether inside, the side, and the places on outlines (shell, curve, fraction)."""

    def __init__(self, m):
        self.shell, self.uv, self.E, self.E2 = np.zeros(m, int), np.zeros((m, 2)), np.zeros((m, 2, 2)), np.zeros((m, 2))
        self.free, self.inner, self.s, self.curve, self.f = np.zeros((m, 2)), np.ones(m, bool), np.ones(m), np.full(m, -1), np.zeros(m)
        self.above = np.ones(m, bool)                           # not beside the surface: its side is known

    def take(self, on):
        r = _Feet(0)
        r.__dict__ = {k: v[on] for k, v in self.__dict__.items()}
        return r


def _move(Y, d):
    """Point and base vectors at a place moved by the small d."""
    y = Y[:, 0] + _v(d[:, 0]) * Y[:, 1] + _v(d[:, 1]) * Y[:, 2]
    return y, Y[:, 1] + _v(d[:, 0]) * Y[:, 3] + _v(d[:, 1]) * Y[:, 5], Y[:, 2] + _v(d[:, 0]) * Y[:, 5] + _v(d[:, 1]) * Y[:, 4]


def _solve2(H, f):
    D = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0]
    return np.stack([H[:, 1, 1] * f[:, 0] - H[:, 0, 1] * f[:, 1], H[:, 0, 0] * f[:, 1] - H[:, 1, 0] * f[:, 0]], 1) / _v(D)


def _frame(arm, n, a, b):
    """Coefficients of a vector in the base n, a, b, with n normal to the others."""
    G = np.stack([np.stack([_dot(a, a), _dot(a, b)], 1), np.stack([_dot(a, b), _dot(b, b)], 1)], 1)
    c = _solve2(G, np.stack([_dot(arm, a), _dot(arm, b)], 1))
    return _dot(arm, n), c[:, 0], c[:, 1]


def _touch(xm, Y, feet, shift):
    """Closest point next to the one found: one step of Newton's method, which has the exact derivatives. Returns the move in the (u, v) plane, point, base vectors, their normal, the contact normal and the distance."""
    y, a, b = _move(Y, shift)
    r = xm - y
    M = np.stack([np.stack([_dot(a, a) - _dot(r, Y[:, 3]), _dot(a, b) - _dot(r, Y[:, 5])], 1), np.stack([_dot(a, b) - _dot(r, Y[:, 5]), _dot(b, b) - _dot(r, Y[:, 4])], 1)], 1)
    f = np.stack([_dot(r, a), _dot(r, b)], 1)
    H = np.swapaxes(feet.E, 1, 2) @ M @ feet.E
    H[:, 0, 0] -= _dot(f, feet.E2)
    H[:, 0, 0] += 1 - feet.free[:, 0]
    H[:, 1, 1] += 1 - feet.free[:, 1]
    d = shift + np.einsum("mij,mj->mi", feet.E, _solve2(H, np.einsum("mji,mj->mi", feet.E, f)))
    y, a, b = _move(Y, d)
    nb = _unit(_cross(a, b))
    r = xm - y
    with np.errstate(all="ignore"):
        n = np.where(_v(feet.inner), _v(feet.s) * nb, _v(feet.s) * r / _norm(r)[:, None])
    return d, y, a, b, nb, n, _dot(n, r)


def _push(q, N, a, b):
    """Forces on the base vectors a, b that do the same work as q on their unit normal."""
    J = _norm(N)[:, None]
    n = N / J
    q = (q - _v(_dot(q, n)) * n) / J
    return _cross(b, q), _cross(q, a)


def _law(Z, feet, feet0, body, friction):
    """Forces of the contact per area on the 27 numbers of the watched point and its opponent, in the sense of internal forces, the new elastic slip, and (depth, normal, traction, limit, trial slip).

    Z: inputs, shape (m, BODY + numbers of the body), all numbers may be complex. feet, feet0: closest points of now and of the last state. body: rigid body or None."""
    if not len(Z):
        return np.zeros((0, 27)), np.zeros((0, 3)), (np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    x, a1, a2 = (Z[:, i:i + 3] for i in (0, 3, 6))
    k, mu, limit, ma, ea, mb, eb, eb0, kt = (Z[:, i] for i in range(NUMBERS, NUMBERS + 9))
    N = _cross(a1, a2)
    na = _unit(N)
    xm = x + _v(ea) * na
    m = len(Z)
    out = np.zeros((m, 27), complex if np.iscomplexobj(Z) else float)
    if body is None:
        Y = Z[:, FOOT:OLD].reshape(m, 6, 3)
        d, y, b1, b2, nb, n, gap = _touch(xm, Y, feet, Z[:, SHIFT:SHIFT + 2])
        depth = ma + mb + eb * _dot(n, nb) - gap
    else:
        gap, n = _against(body, xm, Z, 0)
        depth = ma - gap
    F = _v(k * depth) * n
    t = np.zeros_like(out[:, :3])
    new, limit_now, size = np.zeros_like(t), np.zeros_like(k), np.zeros_like(k)
    if friction:
        q, c1, c2 = (Z[:, NOW0 + i:NOW0 + i + 3] for i in (0, 3, 6))
        n0a = _unit(_cross(c1, c2))
        xm0 = q + _v(ea) * n0a
        if body is None:
            Y0 = Z[:, FOOT0:SLIP].reshape(m, 6, 3)
            d0, y0, e1, e2, n0b, n0, gap0 = _touch(xm0, Y0, feet0, Z[:, SHIFT0:SHIFT0 + 2])
            depth0 = ma + mb + eb0 * _dot(n0, n0b) - gap0
        else:
            gap0, n0 = _against(body, xm0, Z, 12)
            depth0 = ma - gap0
        spot = xm0 - _v(ma) * n0                                # the touching points of the last state, as material points of both
        c = _frame(spot - q, n0a, c1, c2)
        pa = x + _v(c[0]) * na + _v(c[1]) * a1 + _v(c[2]) * a2
        pb = spot - Z[:, SLIP:SLIP + 3]
        if body is None:
            c = _frame(pb - y0, n0b, e1, e2)
            z, f1, f2 = _move(Z[:, OLD:NOW0].reshape(m, 6, 3), d0)
            pb = z + _v(c[0]) * _unit(_cross(f1, f2)) + _v(c[1]) * f1 + _v(c[2]) * f2
        elif body.moves:                                        # carried on by the body
            (u, Q), (u0, Q0), p = _pose_of(body, Z, 0), _pose_of(body, Z, 12), _centre_of(body, Z)
            pb = np.einsum("mij,mj->mi", Q, np.einsum("mji,mj->mi", Q0, pb - u0 - p)) + u + p
        G = pa - pb
        G = G - _v(_dot(G, n)) * n
        with np.errstate(all="ignore"):
            G = G * _v(np.where(depth0.real > 0, 1.0, np.where(depth.real > 0, depth / (depth - depth0), 0.0)))      # 0/0 for a point that just touches, now and before
        size = np.where(_dot(G, G).real > 0, np.sqrt(np.where(_dot(G, G).real > 0, _dot(G, G), 1)), 0)
        cone = np.where(depth.real > 0, mu * k * depth, 0)      # rounding can put a touching point outside
        limit_now = np.where(cone.real < limit.real, cone, limit)
        slides = (kt * size).real > limit_now.real
        t = -_v(np.where(slides, limit_now / np.where(slides, size, 1), kt)) * G
        new = -t / _v(kt)
        arm = xm - _v(ma) * n - x
        c = _frame(arm, na, a1, a2)
        g1, g2 = _push(_v(c[0]) * t, N, a1, a2)
        out[:, 3:6] = _v(c[1]) * t + g1
        out[:, 6:9] = _v(c[2]) * t + g2
    out[:, :3] = F + t
    g1, g2 = _push(_v(ea) * F, N, a1, a2)
    out[:, 3:6] += g1
    out[:, 6:9] += g2
    if body is not None and body.loose is not None:             # force on the body, and moment about its centre in the axes that turn with it
        u, Q = _pose_of(body, Z, 0)
        out[:, 9:12] = -(F + t)
        out[:, 12:15] = np.einsum("mji,mj->mi", Q, _cross(xm - _v(ma) * n - u - _centre_of(body, Z), -(F + t)))
    if body is None:
        cy, cu, cv = -(F + t), 0 * t, 0 * t
        if friction:
            c = _frame(xm - _v(ma) * n - y, nb, b1, b2)
            g1, g2 = _push(_v(c[0]) * t, _cross(b1, b2), b1, b2)
            cu, cv = -_v(c[1]) * t - g1, -_v(c[2]) * t - g2
        du, dv = _v(d[:, 0]), _v(d[:, 1])                       # led back to the place of the functions
        out[:, 9:] = np.concatenate([cy, cu + du * cy, cv + dv * cy, du * cu, dv * cv, dv * cu + du * cv], 1)
    return -out, new, (depth, n, t, limit_now, size)


def _numbers(body, Z):
    """Numbers of the rigid body, the same in all rows of the inputs."""
    return Z[0, BODY:BODY + len(body.par)]


def _pose_of(body, Z, k):
    """Displacement and turn of the body now (k = 0) or in the last state (k = 12)."""
    i = BODY + len(body.par) + k
    return Z[:, i:i + 3], Z[:, i + 3:i + 12].reshape(-1, 3, 3)


def _centre_of(body, Z):
    return body._centre(_numbers(body, Z))


def _against(body, x, Z, k):
    """Distances from a rigid body and its unit normals, for a body that moves in its own axes."""
    par = _numbers(body, Z)
    if not body.moves:
        return body.gap(x, par), body.slope(x, par)
    (u, Q), p = _pose_of(body, Z, k), _centre_of(body, Z)
    y = np.einsum("mji,mj->mi", Q, x - u - p) + p
    return body.gap(y, par), np.einsum("mij,mj->mi", Q, np.broadcast_to(body.slope(y, par), y.shape))


class _Group:
    """Opponents joined smoothly and with the same faces: the closest point is searched on all of them."""

    def __init__(self, model, shells, own=None):
        self.model, self.shells, self.own = model, shells, own  # own: for contact of a shell with itself, the watched points in the reference, their normals, and the reach of the neighbours
        self.R, self.uv, self.kind, self.curves, self.turned = [], [], [], {}, np.ones(len(shells))
        for i in shells:
            s = model.shells[i]
            P = s.patch
            for name, U, p in (("u", P.U, P.p), ("v", P.V, P.q)):
                x, m = np.unique(U[p + 1:-p - 1], return_counts=True)
                if len(m) and m.max() >= p:
                    raise ValueError(f"contact with sliding over the shell {i}: its functions have a corner at the knot {name} = {x[m.argmax()]:.6g}, where the closest point can jump. Use smooth knots, or two shells with a joint")
            x = [np.unique(np.concatenate([np.linspace(a, b, p + 2) for a, b in zip(np.unique(U)[:-1], np.unique(U)[1:])])) for U, p in ((P.U, P.p), (P.V, P.q))]
            uv = np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 2)
            kind = np.full(len(uv), -1)
            f = np.zeros(len(uv))
            if s.trimmed:
                if getattr(s, "_spline", None) is None:
                    raise ValueError(f"contact with sliding over the shell {i}, a trimmed patch without its CAD face: use Structure.from_shape")
                keep = _within(s, uv)
                uv, kind, f = uv[keep], kind[keep], f[keep]
                for c in s._spline.outline:
                    if c.slit:
                        continue
                    self.curves[i, c.index] = c
                    g = np.linspace(0, 1, 65)
                    uv, kind, f = np.r_[uv, self._clip(P, c.point_at(g)[0])], np.r_[kind, np.full(65, c.index)], np.r_[f, g]
            self.R.append(P.functions(uv)[:3])
            self.uv.append((uv, kind, f))
        first = model._first
        self.part = [slice(first[i], first[i + 1]) for i in shells]
        X = np.concatenate([s.patch.P.reshape(-1, 3) for s in model.shells])
        S = [R[0] @ X[p] for R, p in zip(self.R, self.part)]
        self.wide = [2.2 * np.median(cKDTree(x).query(x, 2)[0][:, 1]) + self._cell(model.shells[i].patch) for i, x in zip(shells, S)]
        self.beside = {}                                        # which points of the search are neighbours
        self.S0, self.far = S, 0.0 if own is None else 2 * own[2] + 2 * max(self.wide)
        self._orient(X, S)

    @staticmethod
    def _clip(P, uv):
        return np.clip(uv, (P.U[0], P.V[0]), (P.U[-1], P.V[-1]))

    @staticmethod
    def _cell(P):
        """Half the diagonal of the largest cell between the points of the search."""
        b = P.boxes
        c = P.evaluate(np.r_[b[:, :2], b[:, 2:], b[:, [0, 3]], b[:, [2, 1]]]).reshape(4, -1, 3)
        return 0.6 * max(np.linalg.norm(c[0] - c[1], axis=1).max(), np.linalg.norm(c[2] - c[3], axis=1).max()) / (min(P.p, P.q) + 1)

    def _orient(self, X, S):
        """Signs that make the normals of neighbours alike, from shell to shell."""
        N = [_unit(_cross(R[1] @ X[p], R[2] @ X[p]) + 1e-300) for R, p in zip(self.R, self.part)]
        done, trees = {0}, [cKDTree(s) for s in S]
        while len(done) < len(S):
            i, j, a, b = min(((i, j, *(lambda d, k: (d.min(), (d.argmin(), k[d.argmin()])))(*trees[j].query(S[i]))) for i in done for j in range(len(S)) if j not in done), key=lambda x: x[2])
            self.turned[j] = self.turned[i] * (1 if _dot(N[i][b[0]], N[j][b[1]]) > 0 else -1)
            done.add(j)

    def search(self, x, Y, reach, side, who=None):
        """Closest points on the deformed opponents Y of the points x.

        reach: distance up to which exact places are needed; side: sides of the last state, 1, -1 or 0 for unknown.
        who: numbers of the points if not all are asked. Returns the numbers of the points with exact places, the places, and the sides of all."""
        m, who = len(x), np.arange(len(x)) if who is None else who
        best, near, now = np.full(m, np.inf), np.zeros(m, bool), np.zeros(m)
        S, seeds = [R[0] @ Y[p] for R, p in zip(self.R, self.part)], []
        for j, s in enumerate(S):
            R, p = self.R[j], self.part[j]
            n = self.turned[j] * _cross(R[1] @ Y[p], R[2] @ Y[p])
            # a shell that touches itself: the closest place that lies above or below, and the closest one at all; the sides belong to the first, since the second may be beside the point
            for d, at in [cKDTree(s).query(x)] if self.own is None else self._others(j, s, x, who, _unit(n)):
                seeds.append((j, at))
                ok = np.isfinite(d)
                at0 = np.where(ok, at, 0)
                r = x - s[at0]
                c = _dot(r, n[at0]) / np.maximum(_norm(r) * _norm(n[at0]), 1e-300)
                closer = ok & (d < best) & ((np.abs(c) > 0.5) | (self.own is None))
                now[closer] = np.where(np.abs(c) > 0.5, np.sign(c), 0)[closer]
                best = np.where(closer, d, best)
                near |= ok & (d < reach + self.wide[j])
        near |= now * side < 0
        on = np.flatnonzero(near)
        feet, dist = _Feet(len(on)), np.full(len(on), np.inf)
        for j, at in seeds:
            to = np.where(at[on] < len(S[j]), _norm(x[on] - S[j][np.minimum(at[on], len(S[j]) - 1)]), np.inf)
            ok = to < np.maximum(np.where(np.isfinite(best[on]), best[on], 0), reach) + 2 * self.wide[j]
            if ok.any():
                q = np.flatnonzero(ok)
                f, d = self._project(j, x[on[q]], Y, at[on[q]])
                if self.own is not None:                        # the search came back to the point itself
                    d = np.where(self._same(who[on[q]], self.model.shells[self.shells[j]].patch.evaluate(f.uv)), np.inf, d)
                better = d < dist[q] * (1 - 1e-12)
                for k, v in feet.__dict__.items():
                    v[q[better]] = getattr(f, k)[better]
                dist[q[better]] = d[better]
        keep = np.isfinite(dist)
        on, feet, dist = on[keep], feet.take(keep), dist[keep]
        turned = self.turned[np.searchsorted(self.shells, feet.shell)] if len(on) else np.zeros(0)
        exact = np.where(feet.above, feet.s * turned, 0)        # the place where the points are; the forces remember where they came from
        now[on] = exact
        feet.s = np.where(feet.inner, np.where(side[on] != 0, side[on], exact) * turned, np.where(side[on] * exact < 0, -1.0, 1.0))        # at an edge -1 for a point that went through the shell
        return on, feet, now

    def _same(self, i, Z):
        """Whether places Z of the reference are neighbours of the watched points i on the same shell: close, and beside them rather than above."""
        X, n, reach = self.own
        r = Z - X[i]
        l = _norm(r)
        return (l < reach) & (np.abs(_dot(r, n[i])) < 0.7 * l + 1e-9 * reach)

    def _others(self, j, s, x, who, normals):
        """Closest points of the search within the distance `far` that are no neighbours in the reference: first those that lie above or below the shell, then any."""
        near = cKDTree(x).sparse_distance_matrix(cKDTree(s), self.far, output_type="coo_matrix")
        i, k, v = near.row, near.col, near.data
        if j not in self.beside and len(s) * len(self.own[0]) < 2e7:
            a, b = np.indices((len(self.own[0]), len(s))).reshape(2, -1)
            self.beside[j] = self._same(a, self.S0[j][b]).reshape(-1, len(s))
        good = ~(self.beside[j][who[i], k] if j in self.beside else self._same(who[i], self.S0[j][k]))
        i, k, v = i[good], k[good], v[good]
        o = np.argsort(-v)                                      # the closest one is written last
        i, k, v = i[o], k[o], v[o]
        for use in np.abs(_dot(x[i] - s[k], normals[k])) > 0.5 * v, slice(None):
            d, at = np.full(len(x), np.inf), np.full(len(x), len(s))
            d[i[use]], at[i[use]] = v[use], k[use]
            yield d, at

    def _project(self, j, x, Y, seed):
        i = self.shells[j]
        P, B, (uv, kind, f) = self.model.shells[i].patch, Y[self.part[j]], self.uv[j]
        feet = _Feet(len(x))
        feet.shell[:] = i
        start = uv[seed]
        c, R = _closest(P, x, B, start)
        lo, hi = np.array([P.U[0], P.V[0]]), np.array([P.U[-1], P.V[-1]])
        r = x - R[0]
        stop = np.stack([((c[:, k] <= lo[k]) & (_dot(r, R[k + 1]) < 0)) | ((c[:, k] >= hi[k]) & (_dot(r, R[k + 1]) > 0)) for k in (0, 1)], 1)
        feet.uv, feet.inner = c, ~stop.any(1)
        feet.E[:, 0, 0], feet.E[:, 1, 1] = ~stop[:, 0], ~stop[:, 1]
        feet.free = 1.0 - stop
        mine = [k for k in self.curves if k[0] == i]
        if mine:
            out = ~feet.inner
            out[feet.inner] = ~_within(self.model.shells[i], c[feet.inner])
            q = np.flatnonzero(out)
            if len(q):
                self._on_outline(feet, q, x[q], P, B, mine)
                R = P._net_at(feet.uv, B, 3)
        y, a, b = R
        n = _cross(a, b)
        c = _dot(x - y, n)
        feet.s, feet.above = np.where(c < 0, -1.0, 1.0), feet.inner | (np.abs(c) > 0.5 * _norm(x - y) * _norm(n))
        return feet, _norm(x - y)

    def _on_outline(self, feet, q, x, P, B, mine):
        """Closest points on the outline of a trimmed shell."""
        best = np.full(len(q), np.inf)
        for key in mine:
            c, g = self.curves[key], np.linspace(0, 1, 65)
            S = P.evaluate(self._clip(P, c.point_at(g)[0]), B)
            f = g[cKDTree(S).query(x)[1]]
            for _ in range(40):
                p, t, _ = c.point_at(f)
                p, h = self._clip(P, p), 1e-5
                t2 = self._bend(c, f, h)
                y, a, b, aa, bb, ab = P._net_at(p, B)
                T = _v(t[:, 0]) * a + _v(t[:, 1]) * b
                T2 = _v(t[:, 0]**2) * aa + _v(t[:, 1]**2) * bb + _v(2 * t[:, 0] * t[:, 1]) * ab + _v(t2[:, 0]) * a + _v(t2[:, 1]) * b
                r = x - y
                H = _dot(T, T) - _dot(r, T2)
                H = np.where(H > 0.05 * _dot(T, T), H, _dot(T, T))
                new = np.clip(f + _dot(r, T) / H, 0, 1)
                step = np.abs(new - f).max()
                f = new
                if step < 1e-14:
                    break
            p, t, _ = c.point_at(f)
            p = self._clip(P, p)
            y, a, b = P._net_at(p, B, 3)
            g = _dot(x - y, _v(t[:, 0]) * a + _v(t[:, 1]) * b)
            stop = ((f <= 0) & (g < 0)) | ((f >= 1) & (g > 0))
            d = _norm(x - y)
            w = d < best * (1 - 1e-12)
            best[w], i = d[w], q[w]
            feet.uv[i], feet.f[i], feet.curve[i], feet.inner[i], feet.E[i] = p[w], f[w], key[1], False, 0
            feet.E[i, :, 0], feet.E2[i] = np.where(_v(stop[w]), 0, t[w]), np.where(_v(stop[w]), 0, self._bend(c, f, 1e-5)[w])
            feet.free[i] = np.stack([1.0 - stop[w], 0 * f[w]], 1)

    @staticmethod
    def _bend(c, f, h):
        """Second derivative of an outline along its fraction."""
        a, b = np.clip(f - h, 0, 1), np.clip(f + h, 0, 1)
        return (c.point_at(b)[1] - c.point_at(a)[1]) / _v(b - a)


class Sliding(Levels):
    """Contact of one shell with a rigid body or with a group of shells, with large sliding and friction. Made by ``add_contact``.

    Parameters
    ----------
    model : Shell or Structure
        The model.
    a : int
        Number of the shell whose points are watched.
    other : structiga.contact.Plane, structiga.contact.Sphere, structiga.contact.Cylinder or list of int
        Rigid body, or the numbers of shells that are joined smoothly and have the same faces. The shell `a` itself may be among them.
    friction : float or structiga.Value
        Coefficient of friction.
    shear_limit : float, structiga.Value or None
        Largest shear traction.
    density : str, int or tuple of int
        Factor of the number of watched points along u and v, or ``"auto"``, see :mod:`structiga.resolution`.
    elements : array_like of int, optional
        Elements in which there are more points, all by default.

    Raises
    ------
    ValueError
        If the faces overlap before any load, or a number is not possible.
    """

    def __init__(self, model, a, other, friction=0.0, shear_limit=None, density="auto", elements=None):
        self.model, self.a, self._args = model, a, (other, friction, shear_limit)
        self.density, self.auto = spec(density)
        self.elements = None if elements is None else tuple(elements)
        self.body, self.b = (other, None) if isinstance(other, _Body) else (None, list(other))
        self.mu, self.limit = float(friction), np.inf if shear_limit is None else float(shear_limit)
        if not 0 <= self.mu < np.inf or not self.limit > 0:
            raise ValueError(f"friction {friction}, shear_limit {shear_limit}: the coefficient must not be negative and the limit must be positive")
        self.rates = {"mu": _rates(friction), "limit": {} if shear_limit is None else _rates(shear_limit)}
        s = model.shells[a]
        if s.outline is not None and len(s.outline[0]) and getattr(s, "_spline", None) is None:
            raise ValueError(f"contact of the shell {a}, a trimmed patch without its CAD face: use Structure.from_shape")
        uv, w, self.moving = rule(s, self.density, elements)
        self.w, side = w, _Side(s, uv, parts(self, uv))
        self.side, self.points = side, self
        self.k = 0.5 / side.spring
        A, B, D = side.stiff
        area = side.J * side.size
        self.kt = 0.5 / (12 * (D / A**2 - B**2 / A**3) + area / (SOFT * A))
        # derivatives of 1 / kt: by the area ratio, and by the stiffnesses
        self.soft_J, self.soft_C = side.size / (SOFT * A), (12 * (3 * B**2 / A**4 - 2 * D / A**3) - area / (SOFT * A**2), side.by_C[1], 12 / A**2)
        z = side._heights()
        self.faces = np.broadcast_to(np.stack([np.ptp(z[..., [0, -1]], -1) / 2, (z[..., 0] + z[..., -1]) / 2], -1), (len(w), 2))
        self.other = np.zeros((len(model.shells), 2))           # half the thickness and the middle of the faces of the opponents
        self.X = np.concatenate([x.patch.P.reshape(-1, 3) for x in model.shells])
        ids, R = side.shell.patch._kernel().functions(0, side.uv)
        self.rows = ids + model._first[a], R[:, :3]             # control points and functions at the watched points
        self.last, self.slip0 = np.zeros(model.n), np.zeros((len(w), 3))
        self.group = None
        if self.b is not None:
            for i in self.b:
                self.other[i] = _faces(model.shells[i], i)
            h = 2 * (self.faces[:, 0].max() + self.other[self.b, 0].max())
            self.group = _Group(model, self.b, (side.R[0] @ side.X, side.normal, 2.5 * h) if a in self.b else None)
        self._spacing = np.sqrt((side.J * side.size).max())
        self.reach = 1.5 * (self.faces.sum(1).max() + np.abs(self.other).sum(1).max())
        self._kept, self.sides = {}, np.zeros(len(w))
        self._middles, self._all = [], None                                      # the last results of _middle
        self.pose = self.pose0 = STILL if self.body is None else self.body._pose(0.0)        # of the rigid body, now and in the last state
        self.placed = True
        self.wrench, self.pull = np.zeros(6), None               # in the adjoint of a free body: factors of its force and moment, and derivatives by both poses
        self.bar, self.back, self.nearest = None, None, np.inf   # in the adjoint of a path: factors of the new elastic slip, and what comes back for the last state
        on, feet, Z = self._state(self.last)
        depth = _law(Z, feet, None, self.body, False)[2][0]
        if len(on) and depth.max() > 2e-6 * self.faces[:, 0].min():
            i = depth.argmax()
            raise ValueError(f"the faces overlap by {depth[i]:.3g} before any load, at the point (u, v) = {tuple(uv[on[i]].tolist())} of the shell {a}: leave the thicknesses between the reference surfaces")

    def _new(self, density, elements):
        return Sliding(self.model, self.a, *self._args, density, elements)

    def memory(self):
        """What it knows of the last state, for the same contact with other watched points.

        Returns
        -------
        tuple
            The displacements, the elastic slip and the places of the points.
        """
        return self.last, self.slip0, self.side.uv

    def recall(self, last, slip, uv):
        """Take a last state from other watched points: each takes the elastic slip of the nearest one.

        Parameters
        ----------
        last, slip, uv : numpy.ndarray
            As from :meth:`memory`.
        """
        if len(uv) != len(self.w) or not np.array_equal(uv, self.side.uv):
            P = self.model.shells[self.a].patch
            size = np.array([np.ptp(P.U), np.ptp(P.V)])
            slip = slip[cKDTree(uv / size).query(self.side.uv / size)[1]] if np.any(slip) else np.zeros_like(self.slip0)
        self.accept(last, slip)

    def gaps(self, d):
        """Places and gaps of the watched points.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        tuple of numpy.ndarray
            Places (u, v), shape (m, 2), and distances between the faces, shape (m,), infinite where no opponent is near.
        """
        r = np.full(len(self.w), np.inf)
        if self.group is None:
            r = self._far(self._middle(d)[0]) - self.faces[:, 0]
        else:
            x, Y = self._middle(d)
            on, feet, _ = self.group.search(x, Y, 0.7 * max(self._spacing, self.reach), self.sides)
            Z = self._inputs(on, feet, Y)
            with np.errstate(all="ignore"):
                r[on] = -_law(Z, feet, None, None, False)[2][0]
        return self.side.uv, r

    # -- states
    def accept(self, d, slip):
        """Take a state as the last one: from it the sliding of the next is measured, and the sides on which the points are.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        slip : numpy.ndarray
            Elastic slip at the points, shape (m, 3).
        """
        self.last, self.slip0 = np.array(d), np.array(slip)
        self._kept = {}
        if self.group is not None:
            self.sides = self._search(self.last, 0 * self.sides)[2]

    def place(self, now, last=None):
        """Put the rigid body where it is.

        Parameters
        ----------
        now, last : numpy.ndarray
            Displacement and matrix of the turn in one row, shape (12,), at the end of the step and in the last state.
        """
        if not np.array_equal(now, self.pose):
            self._kept = {}
        self.pose, self.pose0, self.placed = now, self.pose0 if last is None else last, True

    def _find(self):
        if not self.placed:
            raise ValueError("the rigid body of a contact moves, and its place is only known in the analysis: ask the result of nonlinear(), quasistatic() or transient(), not the model")

    def _far(self, x):
        """Distances of points from the rigid body."""
        self._find()
        b = self.body
        if b.moves:
            p, Q = b._centre(b.par), self.pose[3:].reshape(3, 3)
            x = (x - self.pose[:3] - p) @ Q + p
        return b.gap(x, b.par)

    def follows(self, d):
        """Whether a step from the last state to the displacements d is short enough to notice opponents of a shell that touches itself: they are only searched up to a distance.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements at the end of the step, shape (n,).

        Returns
        -------
        bool
            False if two points could have passed each other unseen.
        """
        if self.group is None or self.group.own is None:
            return True
        i = np.r_[tuple(self.group.part)]
        x = (d - self.last)[:self.X.size].reshape(-1, 3)[i]
        return 2 * _norm(x - x.mean(0)).max() < self.group.far - self.reach

    def release(self):
        """Forget the last state: every point is on the side where it is. A moving body has no place until an analysis puts it somewhere."""
        self.placed = self.body is None or not self.body.moves
        self.last, self.slip0, self.sides, self._kept = np.zeros(self.model.n), np.zeros_like(self.slip0), np.zeros(len(self.w)), {}

    def _own(self, Y, on=slice(None)):
        """Points and base vectors of the shell a at its watched points, shape (m, 3, 3)."""
        ids, R = self.rows
        return R[on] @ Y[ids[on]]

    def _middle(self, d):
        """Middle of the faces at the watched points, and displaced control points."""
        d = d[:self.X.size]
        for q, r in self._middles:                              # asked for several times at one state
            if np.array_equal(q, d):
                return r
        Y = self.X + d.reshape(-1, 3)
        if self._all is None:                                   # points and base vectors of all watched points in one product
            ids, R = self.rows
            m, k = len(ids), ids.shape[1]
            self._all = sp.csr_matrix((R.ravel(), np.repeat(ids, 3, 0).ravel(), np.arange(3 * m + 1) * k), shape=(3 * m, len(self.X)))
        x, a, b = (self._all @ Y).reshape(-1, 3, 3).transpose(1, 0, 2)
        r = x + self.faces[:, 1:] * _unit(_cross(a, b)), Y
        self._middles = [(np.array(d), r), *self._middles[:1]]
        return r

    def _search(self, d, side):
        x, Y = self._middle(d)
        return self.group.search(x, Y, self.reach, side)

    def _state(self, d):
        """Points that may touch, their closest points and the inputs of the law without friction."""
        if "now" in self._kept and np.array_equal(self._kept["now"][0], d):
            return self._kept["now"][1]
        if self.group is None:
            self._find()
        Y = self.X + d[:self.X.size].reshape(-1, 3)
        if self.group is None:
            x = self._middle(d)[0]
            on = np.flatnonzero(self.faces[:, 0] - self._far(x) > -0.5 * self.reach)
            feet = _Feet(len(on))
        else:
            on, feet, _ = self._search(d, self.sides)
        r = on, feet, self._inputs(on, feet, Y)
        self._kept["now"] = np.array(d), r
        return r

    def _inputs(self, on, feet, Y):
        Z = np.zeros((len(on), BODY + (0 if self.body is None else len(self.body.par) + 24 * self.body.moves)))
        Z[:, NOW:NOW + 9] = self._own(Y, on).reshape(-1, 9)
        if self.group is not None:
            Z[:, FOOT:OLD] = self._at(feet, Y)
            Z[:, MB:EB0] = self.other[feet.shell]
        else:
            Z[:, BODY:] = np.r_[self.body.par, self.pose, self.pose0] if self.body.moves else self.body.par
        Z[:, KT], Z[:, K], Z[:, MU], Z[:, LIMIT], Z[:, MA:EA + 1] = self.kt[on], self.k[on], self.mu, self.limit, self.faces[on]
        return Z

    def _at(self, feet, Y):
        """Six derivatives of the deformed opponents at the closest points, side by side."""
        r = np.zeros((len(feet.s), 18))
        for i in np.unique(feet.shell):
            o = feet.shell == i
            y = Y[self.model._first[i]:self.model._first[i + 1]]
            r[o] = np.concatenate(self.model.shells[i].patch._net_at(feet.uv[o], y), 1)
        return r

    def _touching(self, d):
        """Points in contact, with the inputs of the whole law."""
        on, feet, Z = self._state(d)
        if not len(on):
            return on, feet, feet, Z
        with np.errstate(all="ignore"):
            now = _law(Z, feet, None, self.body, False)[2][0] > 0
        on, feet, Z = on[now], feet.take(now), Z[now]
        feet0 = feet
        if self.mu and len(on):
            Y0 = self.X + self.last[:self.X.size].reshape(-1, 3)
            Z[:, NOW0:NOW0 + 9] = self._own(Y0, on).reshape(-1, 9)
            if self.group is not None:
                x = self._middle(self.last)[0]
                i, feet0, _ = self.group.search(x[on], Y0, np.inf, self.sides[on], on)
                if len(i) < len(on):
                    raise ValueError(f"the shell {self.a} touches itself at points that had no opponent at the start of the step: use smaller steps")
                Z[:, FOOT0:SLIP] = self._at(feet0, Y0)
                Z[:, OLD:NOW0] = self._at(feet0, self.X + d[:self.X.size].reshape(-1, 3))
                Z[:, EB0] = self.other[feet0.shell, 1]
            Z[:, SLIP:NUMBERS] = self.slip0[on]
        return on, feet, feet0, Z

    def _matrix(self, on, feet, orders, a=True):
        """Matrix from all displacements of control points to the inputs: the points and base vectors of the shell a, and derivatives of the opponents at `feet`."""
        rows, cols, data, m = [], [], [], len(on)
        n = 3 * a + orders

        def put(R, points, j, first):
            R = R.tocoo()
            rows.append(points[R.row] * n + j), cols.append(R.col + first), data.append(R.data)
        if a:
            for j in range(3):
                put(self.side.R[j][on], np.arange(m), j, self.model._first[self.a])
        for i in np.unique(feet.shell) if orders else ():
            o = np.flatnonzero(feet.shell == i)
            for j, R in enumerate(self.model.shells[i].patch.functions(feet.uv[o])[:orders]):
                put(R, o, 3 * a + j, self.model._first[i])
        M = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(m * n, len(self.X)))
        return sp.kron(M, sp.identity(3), format="csr")

    def _order(self):
        return 0 if self.group is None else 6

    # -- forces and stiffness, with the names that the models use
    def add_force(self, d, f):
        """Add the forces of the contact, in the sense of internal forces, to a vector.

        Parameters
        ----------
        d, f : numpy.ndarray
            Displacements and the vector, shape (n,).
        """
        on, feet, feet0, Z = self._touching(d)
        if len(on):
            q = _law(Z, feet, feet0, self.body, self.mu > 0)[0] * _v(self.w * self.side.J)[on]
            o = 3 if self._order() else 0
            q, first, g = q[:, :9 + 3 * o].reshape(-1, 3 + o, 3), self.model._first, f[:self.X.size].reshape(-1, 3)
            ids, R = self.rows
            np.add.at(g, ids[on], np.swapaxes(R[on], 1, 2) @ q[:, :3])
            for i in np.unique(feet.shell) if o else ():
                k = feet.shell == i
                g[first[i]:first[i + 1]] += self.model.shells[i].patch._spread(feet.uv[k], q[k, 3:])

    def stiffness(self, d, n):
        """Derivative of the forces with respect to the displacements. It has no symmetry with friction.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        n : int
            Number of the unknowns.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (n, n).
        """
        on, feet, feet0, Z = self._touching(d)
        if not len(on):
            return sp.csr_matrix((n, n))
        rub, o = self.mu > 0, self._order()
        turns = rub or np.any(self.faces[:, 1])
        inputs = [*range(9 if turns else 3), *range(FOOT, FOOT + 3 * o), *(range(OLD, OLD + 9) if rub and o else ())]
        size = 9 + 3 * o + (9 if rub and o else 0)
        D = np.zeros((len(on), 9 + 3 * o, size))
        for part, f, _ in self._rates(Z, feet, feet0, inputs):
            D[:, :, part] = np.moveaxis(f[:, :, :9 + 3 * o], 0, 2)
        D *= (self.w * self.side.J)[on][:, None, None]
        M = self._matrix(on, feet, o)
        C = M
        if size > 9 + 3 * o:
            k = 3 + o                                           # the rows of a point follow each other
            C = sp.vstack([M, self._matrix(on, feet0, 3, False)]).tocsr()
            p = np.concatenate([np.arange(len(on) * 3 * k).reshape(-1, 3 * k), len(on) * 3 * k + np.arange(len(on) * 9).reshape(-1, 9)], 1)
            C = C[p.ravel()]
        m = len(on)
        S = sp.bsr_matrix((D, np.arange(m), np.arange(m + 1)), shape=(m * D.shape[1], m * size))
        Q = (M.T @ (S @ C)).tocoo()
        return sp.csr_matrix((Q.data, (Q.row, Q.col)), shape=(n, n))

    def body_force(self, d):
        """Force on the shell and its moment about the centre of a free body, in the axes of the body: with the other sign those on the body.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        numpy.ndarray
            Shape (6,).
        """
        on, feet, feet0, Z = self._touching(d)
        return (self.w * self.side.J)[on] @ _law(Z, feet, feet0, self.body, self.mu > 0)[0][:, 9:15] if len(on) else np.zeros(6)

    def body_stiffness(self, d, n, T):
        """Derivatives with the motion of a free body.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        n : int
            Number of the unknowns.
        T : numpy.ndarray
            Derivative of the pose with respect to six numbers of the motion, shape (12, 6).

        Returns
        -------
        tuple of numpy.ndarray
            Derivatives of the forces on the shell with respect to the motion, shape (n, 6), of :meth:`body_force` with respect to the displacements, shape (6, n), and to the motion, shape (6, 6).
        """
        on, feet, feet0, Z = self._touching(d)
        A, B, C = np.zeros((n, 6)), np.zeros((6, n)), np.zeros((6, 6))
        if not len(on):
            return A, B, C
        wJ, (ids, R), m = (self.w * self.side.J)[on], self.rows, len(on)
        y, i = np.tile(Z.astype(complex), (6, 1)), Z.shape[1] - 24
        y[:, i:i + 12] += SMALL * 1j * np.repeat(T.T, m, 0)
        at = np.tile(np.arange(m), 6)
        f = _law(y, feet.take(at), feet0.take(at), self.body, self.mu > 0)[0].imag.reshape(6, m, 27) / SMALL * _v(wJ)
        for k in range(6):
            x = np.zeros((len(self.X), 3))
            np.add.at(x, ids[on], np.swapaxes(R[on], 1, 2) @ f[k, :, :9].reshape(m, 3, 3))
            A[:self.X.size, k], C[:, k] = x.ravel(), f[k, :, 9:15].sum(0)
        D = np.zeros((m, 9, 6))
        for part, f, _ in self._rates(Z, feet, feet0, range(9)):
            D[:, part] = np.moveaxis(f[:, :, 9:15], 0, 1)
        D = (D * wJ[:, None, None]).reshape(m, 3, 18)
        x = np.zeros((len(self.X), 18))
        np.add.at(x, ids[on], np.swapaxes(R[on], 1, 2) @ D)
        B[:, :self.X.size] = np.moveaxis(x.reshape(-1, 3, 6), 2, 0).reshape(6, -1)
        return A, B, C

    def _rates(self, Z, feet, feet0, inputs, most=60000):
        """Derivatives of the forces and of the new elastic slip by inputs of the law, several inputs at once: their numbers, and arrays (inputs, points, components)."""
        m, n = len(Z), max(most // len(Z), 1)
        for first in range(0, len(inputs), n):
            part = inputs[first:first + n]
            k = len(part)
            y, at = np.tile(Z.astype(complex), (k, 1)), np.tile(np.arange(m), k)
            y[np.arange(k * m), np.repeat(part, m)] += SMALL * 1j
            f, g, _ = _law(y, feet.take(at), feet0.take(at), self.body, self.mu > 0)
            yield part, f.imag.reshape(k, m, -1) / SMALL, g.imag.reshape(k, m, 3) / SMALL

    def advance(self, d):
        """Elastic slip at the end of a step.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements at the end, shape (n,).

        Returns
        -------
        numpy.ndarray
            Shape (m, 3), zero where nothing touches.
        """
        r = np.zeros_like(self.slip0)
        if self.mu:
            on, feet, feet0, Z = self._touching(d)
            if len(on):
                r[on] = _law(Z, feet, feet0, self.body, True)[1]
        return r

    def _switches(self, on, now):
        """Smallest distance of a point from a change between open and closed, or stick and slip, relative to the largest pressure or to the limit of the traction."""
        depth, _, t, limit, size = now
        k = self.kt[on]
        r = np.min(depth) / np.max(depth)
        if self.mu:
            r = min(r, np.min(np.abs(k * size - limit) / limit))
        return float(r)

    def gradient(self, d, v, total, bar=None):
        """Add the derivative of v . (forces) for a fixed v, and of the new elastic slip.

        Parameters
        ----------
        d, v : numpy.ndarray
            Displacements and the fixed vector, shape (n,).
        total : dict or None
            The sums, changed in place: see :func:`structiga.contact.d_contact`. None for the derivative with respect to the displacements alone.
        bar : numpy.ndarray, optional
            Factors of the new elastic slip, shape (m, 3): the derivative of their product is added too.

        Returns
        -------
        tuple of numpy.ndarray
            Derivatives with respect to the displacements now, those of the last state and the elastic slip of that state.

        Raises
        ------
        ValueError
            If a point changes between open and closed, or stick and slip, exactly at this state: there is no derivative.
        """
        n3, first = self.X.size, self.model._first
        out, self.pull = (np.zeros(len(v)), np.zeros(len(v)), np.zeros_like(self.slip0)), np.zeros(24)
        on, feet, feet0, Z = self._touching(d)
        if not len(on):
            return out
        rub, o = self.mu > 0, self._order()
        V, Y = v[:n3].reshape(-1, 3), self.X + d[:n3].reshape(-1, 3)
        Y0 = self.X + self.last[:n3].reshape(-1, 3)
        zeta = (self._matrix(on, feet, 3 if o else 0) @ v[:n3]).reshape(len(on), -1)
        mine = np.zeros((len(on), 3)) if bar is None else bar[on]
        force, _, now = _law(Z, feet, feet0, self.body, rub)
        near = self._switches(on, now)
        self.nearest = near
        if total is not None and near < 1e-9:
            raise ValueError(f"the shell {self.a} has a point that {'starts to slip or to touch' if rub else 'starts to touch'} exactly at a state of the path (relative distance {near:.1g}): the result has different derivatives on both sides. "
                             "Change the steps or the design a little")
        w, J = self.w[on], self.side.J[on]
        z2 = np.zeros((len(on), 27))
        z2[:, :zeta.shape[1]] = zeta
        if o:                                                   # the values of v at the closest point move with it
            z2[:, 9:] = self._at(feet, V)
        loose = self.body is not None and self.body.loose is not None
        if loose:
            z2[:, 9:15] = self.wrench
        work = np.sum(force * z2, 1)
        use = [*range(NOW, FOOT), K, MA, EA] + ([*range(FOOT, FOOT + 18), MB, EB, SHIFT, SHIFT + 1] if o else [])
        if rub:
            use += [*range(NOW0, NOW0 + 9), *range(SLIP, NUMBERS), MU, KT] + ([LIMIT] if np.isfinite(self.limit) else []) + ([*range(OLD, NOW0), *range(FOOT0, SLIP), EB0, SHIFT0, SHIFT0 + 1] if o else [])
        if total is None:
            use = [i for i in use if i < NOW0]
        if loose:
            use += [*range(Z.shape[1] - 24, Z.shape[1])]
        y, D = Z.astype(complex), np.zeros(Z.shape)
        for part, f, g in self._rates(Z, feet, feet0, use):
            D[:, part] = (w * J * np.sum(f * z2, 2) + np.sum(g * mine, 2)).T
        if loose:
            self.pull = D[:, -24:].sum(0)
        if self.body is not None and total is not None:
            for name, r in self.body.rates.items():
                y[:, BODY:BODY + len(r)] = self.body.par + SMALL * 1j * r
                f, g, _ = _law(y, feet, feet0, self.body, rub)
                x = float(np.sum(w * J * np.sum(f.imag * z2, 1) + np.sum(g.imag * mine, 1)) / SMALL)
                total["moved"][name] = total["moved"].get(name, 0.0) + x

        def put(i, R, o, j, c, f, points=None):                 # sum(c D_j f) of a shell i at the points o; points: where the derivative with respect to f is added
            part = slice(first[i], first[i + 1])
            if points is not None:
                x = R[j].T @ c
                points[3 * first[i]:3 * first[i + 1]] += x.ravel()
                if total is None:
                    return
                total["P"][part] += x
            if total is None:
                return
            total["w"][part] += _by_weights(self.model.shells[i].patch, R, j, c, f[part])
        lift = _v(w * J)
        A = [R[on] for R in self.side.R[:3]]
        for j in range(3):
            put(self.a, A, on, j, D[:, NOW + 3 * j:NOW + 3 * j + 3], Y, out[0])
            put(self.a, A, on, j, lift * force[:, 3 * j:3 * j + 3], V)
            if rub:
                put(self.a, A, on, j, D[:, NOW0 + 3 * j:NOW0 + 3 * j + 3], Y0, out[1])
        if o:
            for i in np.unique(feet.shell):
                q = np.flatnonzero(feet.shell == i)
                R = self.model.shells[i].patch.functions(feet.uv[q])
                for j in range(6):
                    put(i, R, q, j, D[q, FOOT + 3 * j:FOOT + 3 * j + 3], Y, out[0])
                    put(i, R, q, j, (lift * force[:, 9 + 3 * j:12 + 3 * j])[q], V)
            for i in np.unique(feet0.shell) if rub else ():
                q = np.flatnonzero(feet0.shell == i)
                R = self.model.shells[i].patch.functions(feet0.uv[q])
                for j in range(6):
                    put(i, R, q, j, D[q, OLD + 3 * j:OLD + 3 * j + 3], Y, out[0])
                    put(i, R, q, j, D[q, FOOT0 + 3 * j:FOOT0 + 3 * j + 3], Y0, out[1])
            if total is None:
                return out
            self._outlines(feet, D[:, SHIFT:SHIFT + 2], total)
            if rub:
                self._outlines(feet0, D[:, SHIFT0:SHIFT0 + 2], total)
        if total is None:
            return out
        out[2][on] = D[:, SLIP:NUMBERS]
        # area, spring and faces of the shell a
        s, X = self.side, self.X[first[self.a]:first[self.a + 1]]
        by_spring = -2 * self.k[on]**2 * D[:, K]
        by_shear = -2 * self.kt[on]**2 * D[:, KT]
        n, (a1, a2) = s.normal[on] * _v(w * work + by_spring * s.by_J[on] + by_shear * self.soft_J[on]), [x[on] for x in s.A]
        for j, c in ((1, _cross(a2, n)), (2, _cross(n, a1))):
            put(self.a, A, on, j, c, self.X)
            total["P"][first[self.a]:first[self.a + 1]] += A[j].T @ c
        s.up = np.ones(len(self.w), bool)
        s.add_section(on, by_spring, (D[:, MA] + D[:, EA]) / 2, total, self.a)
        s.up = np.zeros(len(self.w), bool)
        normal, s.by_C = s.by_C, self.soft_C
        s.add_section(on, by_shear, (D[:, MA] - D[:, EA]) / 2, total, self.a)
        s.by_C = normal
        if o:
            for f, c in ((feet, D[:, [MB, EB]]), (feet0, np.stack([0 * w, D[:, EB0]], 1))):
                for i in np.unique(f.shell):
                    m, e = c[f.shell == i].sum(0)
                    q, own = self.model.shells[i].section, total["own"][i]
                    for name, r in zip(q.names, q._d):
                        own[name] = own.get(name, 0.0) + float((m + e) / 2 * r["z"][-1] + (e - m) / 2 * r["z"][0])
        for i, key in ((MU, "mu"), (LIMIT, "limit")):
            for name, r in self.rates[key].items():
                total["moved"][name] = total["moved"].get(name, 0.0) + float(D[:, i].sum() * r)
        if self.moving.shape[1]:                                # the weights change with the outline
            x = np.zeros(len(self.w))
            x[on] = J * work
            for name, r in zip(self.model.shells[self.a].patch.names, x @ self.moving):
                total["moved"][name] = total["moved"].get(name, 0.0) + float(r)
        return out

    def _outlines(self, feet, D, total):
        """Derivatives by the motion of the outlines at which the closest points lie."""
        for i in np.unique(feet.shell):
            for c in np.unique(feet.curve[feet.shell == i]):
                if c < 0:
                    continue
                q = (feet.shell == i) & (feet.curve == c)
                speed = self.group.curves[i, c].point_at(feet.f[q])[2]
                for name, r in zip(self.model.shells[i]._spline.face.model.names, np.einsum("mi,min->n", D[q], speed)):
                    total["moved"][name] = total["moved"].get(name, 0.0) + float(r)

    # -- results
    def results(self, d):
        """Pressures, tractions and gaps at the points of the shell a.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).

        Returns
        -------
        dict
            As from ``contact_results`` of the models.
        """
        m = len(self.w)
        r = dict(shell=self.a, other=self.b if self.body is None else self.body, density=self.density, uv=self.side.uv, x=self._middle(d)[0], gap=np.full(m, np.inf), pressure=np.zeros(m), area=self.w * self.side.J, normal=np.zeros((m, 3)),
                 traction=np.zeros((m, 3)), slides=np.zeros(m, bool), slip=np.zeros(m), opponent=np.full(m, -1), place=np.zeros((m, 2)))
        on, feet, Z = self._state(d)
        if len(on):
            with np.errstate(all="ignore"):
                r["gap"][on] = -_law(Z, feet, None, self.body, False)[2][0]
            if self.group is not None:
                r["opponent"][on], r["place"][on] = feet.shell, feet.uv
        on, feet, feet0, Z = self._touching(d)
        if len(on):
            depth, n, t, limit, size = _law(Z, feet, feet0, self.body, self.mu > 0)[2]
            r["pressure"][on], r["normal"][on], r["traction"][on] = self.k[on] * depth, n, t
            r["slides"][on] = (self.kt[on] * size > limit) & (self.mu > 0)
            r["slip"][on] = np.maximum(size - limit / self.kt[on], 0) if self.mu else 0
        r["force"] = r["area"] @ (_v(r["pressure"]) * r["normal"] + r["traction"])
        return r

    def energies(self, d):
        """Energy stored in the springs of the contact, and that lost by the slip of the last step.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements at the end of the step, shape (n,).

        Returns
        -------
        tuple of float
            Both energies.
        """
        r = self.results(d)
        t = _norm(r["traction"])
        return float(r["area"] @ (r["pressure"]**2 / self.k + t**2 / self.kt)) / 2, float(r["area"] @ (t * r["slip"]))

    def pressed(self, d):
        """Energy stored by the pressures and tractions.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements at the end of the step, shape (n,).

        Returns
        -------
        float
            The energy.
        """
        return self.energies(d)[0]

    def check(self, d):
        """Nothing to warn of: the closest points and the faces are followed.

        Parameters
        ----------
        d : numpy.ndarray
            Displacements, shape (n,).
        """


def _faces(shell, i):
    """Half the thickness and the place of the middle of the faces of an opponent."""
    if shell._varies:
        raise ValueError(f"contact with sliding over the shell {i}: its thickness or offset may not vary, since the slope of its faces would add forces along the surface. Exchange the shells in add_contact")
    if not hasattr(shell.section, "z"):
        raise ValueError("contact needs the faces of the shell: use a Laminate or isotropic as the section")
    z = shell.section.z
    return (z[-1] - z[0]) / 2, (z[-1] + z[0]) / 2


def groups(model, shells):
    """Divide opponents into groups that are joined smoothly and have the same faces; for each group the closest point is searched as on one surface.

    Parameters
    ----------
    model : Structure
        The model.
    shells : list of int
        Numbers of the opponents.

    Returns
    -------
    list of list of int
        The groups.
    """
    P = {i: model.shells[i].patch for i in shells}
    f = {i: _faces(model.shells[i], i) for i in shells}
    size = {i: np.linalg.norm(np.ptp(p.P.reshape(-1, 3), 0)) for i, p in P.items()}
    box = {i: (p.P.reshape(-1, 3).min(0), p.P.reshape(-1, 3).max(0)) for i, p in P.items()}
    up = {i: i for i in shells}

    def root(i):
        while up[i] != i:
            i = up[i]
        return i

    def border(i):
        s = model.shells[i]
        if s.trimmed and getattr(s, "_spline", None) is not None:
            return np.concatenate([_Group._clip(P[i], c.point_at(np.linspace(0.02, 0.98, 25))[0]) for c in s._spline.outline])
        g = np.linspace(0.02, 0.98, 25)
        lo, hi = np.array([P[i].U[0], P[i].V[0]]), np.array([P[i].U[-1], P[i].V[-1]])
        o = 0 * g
        return lo + np.concatenate([np.stack(x, 1) for x in ((g, o), (g, o + 1), (o, g), (o + 1, g))]) * (hi - lo)
    for i in shells:
        for j in shells:
            tol = 1e-6 * max(size[i], size[j])
            if i == j or root(i) == root(j) or np.any(box[i][0] > box[j][1] + tol) or np.any(box[j][0] > box[i][1] + tol):
                continue
            uv = border(i)
            x = P[i].evaluate(uv)
            c, _ = _closest(P[j], x)
            on = _norm(P[j].evaluate(c) - x) < tol
            if on.sum() < 2:
                continue
            n = [_unit(_cross(*(R @ p.P.reshape(-1, 3) for R in p.functions(q[on])[1:3]))) for p, q in ((P[i], uv), (P[j], c))]
            turn = _dot(*n)
            if np.abs(turn).min() > 0.985 and np.allclose((f[i][0], f[i][1] * np.sign(turn[0])), f[j], rtol=1e-9, atol=1e-9 * f[i][0]):
                up[root(i)] = root(j)
    r = {}
    for i in shells:
        r.setdefault(root(i), []).append(i)
    return [sorted(x) for x in r.values()]
